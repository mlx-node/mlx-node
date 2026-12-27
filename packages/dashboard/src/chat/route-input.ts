/**
 * The input law of the Chat routes: every body is checked against its exact field list, and nothing from the page
 * is passed through. Only the message text, its checked attachments (and, in Work, the folder) reach the agent. Text
 * that starts with `/` is a slash command the agent runs (`/yolo` turns every permission prompt off): one whose name
 * the agent would not read, an app command, a blocked or a hidden built-in is refused here, in both modes; the
 * service checks the rest against the conversation's mode and the agent's list (`commands.ts`).
 */

import { ApiError } from '../api/errors.js';
import {
  FIELDS_MAX,
  OPTIONS_MAX as MCP_OPTIONS_MAX,
  VALUE_MAX_CHARS,
  type McpAnswerInput,
  type McpValue,
} from './agent/elicit.js';
import { OPTIONS_MAX, QUESTIONS_MAX, type QuestionAnswerInput } from './agent/questions.js';
import { ANSWER_TOKENS_MAX, ANSWER_TOKENS_MIN, isAnswerTokens } from './answer-tokens.js';
import {
  ATTACH_MAX,
  attachmentView,
  base64Bytes,
  FILE_NUMBERED_MAX_BYTES,
  fileNote,
  folderNote,
  IMAGE_MAX_BASE64_CHARS,
  IMAGE_MAX_BYTES,
  isBase64,
  isFileNoteText,
  isFileSize,
  isFolderNoteText,
  isModelNoteText,
  isNowNoteText,
  isUiNoteText,
  isFolderPathText,
  isPdfNoteText,
  isStageId,
  isToolPdf,
  magicMatches,
  MESSAGE_FILES_MAX_BYTES,
  MESSAGE_IMAGES_MAX_BASE64,
  NAME_IN_MAX_CHARS,
  numberedBytes,
  PAGE_MAX_BASE64_CHARS,
  PAGE_MAX_BYTES,
  PDF_MESSAGE_PAGES,
  PDF_TOOL_MAX_PAGES,
  pdfIdPages,
  pdfNotes,
  safeName,
  SESSION_ID_SIZED,
  storedPictureChars,
  wellFormed,
  utf8Bytes,
  type AttachmentInput,
} from './attachment-rule.js';
import { AUTO_COMPACT_MAX, AUTO_COMPACT_MIN, isAutoCompactName, isAutoCompactTokens } from './auto-compact.js';
import { parseSlash, refusedName, startsWithSlash } from './commands.js';
import { isCallId } from './gmail-account/drafts.js';
import type {
  GmailAccountInput,
  GmailConnectInput,
  GmailDisconnectInput,
  GmailSendInput,
  GmailSwitchesInput,
} from './gmail-account/types.js';
import { IMESSAGE_TRIGGER_MAX } from './imessage-account/settings.js';
import {
  IMESSAGE_ALLOWED_HANDLES_MAX,
  IMESSAGE_DEBOUNCE_MAX_MS,
  IMESSAGE_DEBOUNCE_MIN_MS,
  type IMessagePermissionOpenInput,
  type IMessagePermissionPromptInput,
  type IMessageRemoteControlInput,
  type IMessageSendInput,
  type IMessageSwitchesInput,
} from './imessage-account/types.js';
import { safeId } from './permission-log.js';
import { isProviderId, isSearchProviderId } from './providers/settings.js';
import type { ProviderId, ProviderSelectionInput } from './providers/types.js';
import { chatRouteError } from './route-errors.js';
import { isThinkingLevel } from './thinking-levels.js';
import {
  THINKING_LEVELS,
  type ChatMode,
  type GoalAction,
  type ListedMode,
  type PermissionMode,
  type RewindMode,
  type ThinkingLevel,
} from './types.js';
import type { UiFenceRef } from './ui/feed.js';
import { UI_NODE_ID_MAX } from './ui/store.js';
import type { UiEvent, UiInput, UiValue } from './ui/types.js';
import { UPLOAD_CHUNK_MAX_BYTES, UPLOAD_MAX_BYTES, type UploadChunk } from './upload-store.js';

export const MAX_TEXT_CHARS = 100_000;
const MAX_ID_CHARS = 128;
const MAX_MODEL_ID_CHARS = 512;
export const MAX_FEEDBACK_CHARS = 4_000;
const MAX_CWD_CHARS = 4_096;

/** Whether the first character after leading white space is `/`. */
export const isSlashText = startsWithSlash;

function bad(message: string): ApiError {
  return ApiError.badRequest(message);
}

type FieldKind = 'string' | 'boolean' | 'array' | 'number' | 'object';

/**
 * The body as a plain object whose keys are all in `allowed` with the listed types, and every `required` key set.
 * An unknown key, a wrong type or a missing required key is `E_BAD_REQUEST`.
 */
function exactBody(
  body: unknown,
  allowed: Readonly<Record<string, FieldKind>>,
  required: readonly string[],
): Record<string, unknown> {
  if (typeof body !== 'object' || body === null || Array.isArray(body)) throw bad('The body must be an object.');
  const record = body as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    const kind = Object.hasOwn(allowed, key) ? allowed[key] : undefined;
    if (kind === undefined) throw bad(`Unknown field "${fieldName(key)}".`);
    const value = record[key];
    const fits =
      kind === 'array'
        ? Array.isArray(value)
        : typeof value === kind && (kind !== 'object' || (value !== null && !Array.isArray(value)));
    if (!fits) throw bad(`Field "${fieldName(key)}" has the wrong type.`);
  }
  for (const key of required) if (!Object.hasOwn(record, key)) throw bad(`Field "${key}" is required.`);
  return record;
}

/** A field name as it may appear in an error: short, printable ASCII only. */
function fieldName(key: string): string {
  let out = '';
  for (const ch of key.slice(0, 40)) {
    const code = ch.charCodeAt(0);
    out += code >= 0x20 && code < 0x7f && ch !== '"' ? ch : '?';
  }
  return out;
}

/** Message text: 1 to 100,000 characters, not blank; slash text names a command no mode refuses. */
export function checkText(text: string): string {
  if (text.trim() === '') throw bad('The message is empty.');
  if (text.length > MAX_TEXT_CHARS) throw new ApiError('E_PAYLOAD_TOO_LARGE', 'Too long. 100,000 characters at most.');
  if (isSlashText(text)) {
    const slash = parseSlash(text);
    if (slash === null || refusedName(slash.name)) throw chatRouteError('slash-text');
  }
  return text;
}

function checkMode(value: unknown): ListedMode {
  if (value !== 'chat' && value !== 'work') throw bad('Field "mode" must be "chat" or "work".');
  return value;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hasExactKeys(record: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(record);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(record, key));
}

function checkName(name: unknown): name is string {
  return typeof name === 'string' && name.length > 0 && name.length <= NAME_IN_MAX_CHARS;
}

function checkAttachment(item: unknown): { attachment: AttachmentInput; textBytes: number } {
  const refused = chatRouteError('attachment-refused');
  if (!isPlainObject(item)) throw refused;
  if (item.kind === 'file') {
    if (!hasExactKeys(item, ['kind', 'name', 'text'])) throw refused;
    const { name, text } = item;
    if (!checkName(name)) throw refused;
    if (typeof text !== 'string' || !wellFormed(text) || text.includes('\0') || text.trim() === '') throw refused;
    // The transcript reader takes a resource that starts with a note's line as that note.
    if (isPdfNoteText(text) || isFolderNoteText(text) || isFileNoteText(text)) throw refused;
    if (isModelNoteText(text) || isUiNoteText(text) || isNowNoteText(text)) throw refused;
    const textBytes = numberedBytes(text);
    if (textBytes > FILE_NUMBERED_MAX_BYTES) throw refused;
    return { attachment: { kind: 'file', name: safeName(name), text }, textBytes };
  }
  if (item.kind === 'image') {
    if (!hasExactKeys(item, ['kind', 'mediaType', 'data'])) throw refused;
    const { mediaType, data } = item;
    if (mediaType !== 'image/png' && mediaType !== 'image/jpeg') throw refused;
    if (typeof data !== 'string' || data.length < 4 || data.length > IMAGE_MAX_BASE64_CHARS) throw refused;
    if (!isBase64(data) || base64Bytes(data) > IMAGE_MAX_BYTES || !magicMatches(mediaType, data)) throw refused;
    return { attachment: { kind: 'image', mediaType, data }, textBytes: 0 };
  }
  if (item.kind === 'folder') {
    if (!hasExactKeys(item, ['kind', 'path'])) throw refused;
    const { path } = item;
    if (typeof path !== 'string' || !isFolderPathText(path)) throw refused;
    return { attachment: { kind: 'folder', path }, textBytes: numberedBytes(folderNote(path)) };
  }
  if (item.kind === 'path') {
    if (!hasExactKeys(item, ['kind', 'path', 'bytes'])) throw refused;
    const { path, bytes } = item;
    if (typeof path !== 'string' || !isFolderPathText(path) || !isFileSize(bytes)) throw refused;
    return { attachment: { kind: 'path', path, bytes }, textBytes: numberedBytes(fileNote(path, bytes)) };
  }
  if (item.kind === 'pdf' && Object.hasOwn(item, 'stage')) {
    if (!hasExactKeys(item, ['kind', 'name', 'stage', 'pages'])) throw refused;
    const { name, stage, pages } = item;
    if (!checkName(name) || typeof stage !== 'string' || !isStageId(stage) || !isPageCount(pages)) throw refused;
    return { attachment: { kind: 'pdf', name: safeName(name), stage, pages }, textBytes: 0 };
  }
  if (item.kind === 'pdf') {
    if (!hasExactKeys(item, ['kind', 'name', 'images'])) throw refused;
    const { name, images } = item;
    if (!checkName(name)) throw refused;
    if (!Array.isArray(images) || images.length === 0 || images.length > PDF_MESSAGE_PAGES) throw refused;
    const pages: string[] = [];
    for (const page of images as unknown[]) {
      if (!isPageData(page)) throw refused;
      pages.push(page);
    }
    return { attachment: { kind: 'pdf', name: safeName(name), images: pages }, textBytes: 0 };
  }
  throw refused;
}

/** A page count of the PDF tool: a whole number from 1 to {@link PDF_TOOL_MAX_PAGES}. */
function isPageCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 1 && value <= PDF_TOOL_MAX_PAGES;
}

/** One page image: JPEG of at most {@link PAGE_MAX_BYTES}, as padded base64 with no whitespace. */
function isPageData(page: unknown): page is string {
  if (typeof page !== 'string' || page.length < 4 || page.length > PAGE_MAX_BASE64_CHARS) return false;
  if (!isBase64(page) || base64Bytes(page) > PAGE_MAX_BYTES || !magicMatches('image/jpeg', page)) return false;
  // A page is stored as sent and counted as padded base64, so it must be exactly that or it outgrows its count.
  return page.length === Math.ceil(base64Bytes(page) / 3) * 4;
}

/**
 * The attachments of a message, every limit checked: at most {@link ATTACH_MAX}; a file is well-formed text with no
 * NUL and a cleaned name, and does not start like one of the app's notes; a picture is PNG or JPEG base64 whose first
 * bytes match its type; a PDF is 1 to 20 JPEG pages of at most {@link PAGE_MAX_BYTES} each, as padded base64 with no
 * whitespace, or a stage id and its page count for the PDF tool (the service checks the stage); a folder is a path
 * text {@link isFolderPathText} takes, each path once, and a file sent by its path is such a text and a size (the
 * service checks the folder and the file). In all, at most
 * {@link PDF_MESSAGE_PAGES} pages, one PDF for the tool, {@link MESSAGE_IMAGES_MAX_BASE64} of picture and page base64,
 * and the message text with the numbered file and note text under the agent's prompt cut. Empty is no attachments.
 * Any failure is `attachment-refused`.
 */
export function checkAttachments(value: unknown[], text: string): AttachmentInput[] | undefined {
  if (value.length === 0) return undefined;
  const refused = chatRouteError('attachment-refused');
  if (value.length > ATTACH_MAX) throw refused;
  let bytes = utf8Bytes(text);
  let pages = 0;
  let tool = 0;
  const out: AttachmentInput[] = [];
  const folders = new Set<string>();
  for (const item of value) {
    const { attachment, textBytes } = checkAttachment(item);
    bytes += textBytes;
    if (isToolPdf(attachment)) tool += 1;
    else if (attachment.kind === 'pdf') pages += attachment.images.length;
    else if (attachment.kind === 'folder') {
      if (folders.has(attachment.path)) throw refused;
      folders.add(attachment.path);
    }
    out.push(attachment);
  }
  for (const note of pdfNotes(out, SESSION_ID_SIZED)) bytes += numberedBytes(note);
  if (bytes > MESSAGE_FILES_MAX_BYTES || pages > PDF_MESSAGE_PAGES || tool > 1) throw refused;
  if (storedPictureChars(out.map(attachmentView)) > MESSAGE_IMAGES_MAX_BASE64) throw refused;
  return out;
}

function checkModelId(value: string): string {
  if (value === '' || value.length > MAX_MODEL_ID_CHARS) throw bad('Field "modelId" is not a model id.');
  return value;
}

export interface CreateConversationInput {
  mode: ListedMode;
  text: string;
  modelId?: string;
  cwd?: string;
  /** Work: no folder named; the app makes the conversation's own folder under the scratch root. */
  noFolder?: true;
  /** Work: the New screen's draft id. The mode picked for it is the Control Panel's record, never the page's word. */
  draft?: string;
  /**
   * Work with a draft: the mode the New screen's chip showed at Send. The conversation never starts above it, from the
   * draft's pick or the default in Settings; absent or not a mode, it is Ask.
   */
  shownMode?: PermissionMode;
  attachments?: AttachmentInput[];
  /** Work: the first message asks for plan mode. */
  plan?: boolean;
  /** The thinking level the conversation starts with; absent: the model's default. */
  thinking?: ThinkingLevel;
  /** Start this conversation with opt-in `/perf-metrics` profiling already on. */
  perfMetrics?: boolean;
}

export const PLAN_WORK_ONLY = 'Field "plan" is only accepted in Work mode.';
const PLACE_TWICE = 'Name a folder or no folder, not both.';

export function createConversationInput(body: unknown): CreateConversationInput {
  const record = exactBody(
    body,
    {
      mode: 'string',
      text: 'string',
      modelId: 'string',
      cwd: 'string',
      noFolder: 'boolean',
      draft: 'string',
      shownMode: 'string',
      attachments: 'array',
      plan: 'boolean',
      thinking: 'string',
      perfMetrics: 'boolean',
    },
    ['mode', 'text'],
  );
  const mode = checkMode(record.mode);
  if (record.cwd !== undefined && mode !== 'work') throw bad('Field "cwd" is only accepted in Work mode.');
  if (record.noFolder !== undefined) {
    if (mode !== 'work') throw bad('Field "noFolder" is only accepted in Work mode.');
    if (record.noFolder !== true) throw bad('Field "noFolder" must be true.');
    if (record.cwd !== undefined) throw bad(PLACE_TWICE);
  }
  if (record.draft !== undefined && mode !== 'work') throw bad('Field "draft" is only accepted in Work mode.');
  if (record.shownMode !== undefined && record.draft === undefined) throw bad('Field "shownMode" goes with "draft".');
  if (record.plan !== undefined && mode !== 'work') throw bad(PLAN_WORK_ONLY);
  const input: CreateConversationInput = { mode, text: checkText(record.text as string) };
  if (record.plan !== undefined) input.plan = record.plan as boolean;
  if (record.thinking !== undefined) input.thinking = checkThinking(record.thinking);
  if (record.perfMetrics !== undefined) input.perfMetrics = record.perfMetrics as boolean;
  if (record.modelId !== undefined) input.modelId = checkModelId(record.modelId as string);
  if (record.cwd !== undefined) {
    const cwd = record.cwd as string;
    if (cwd === '' || cwd.length > MAX_CWD_CHARS) throw chatRouteError('cwd-invalid');
    input.cwd = cwd;
  }
  if (record.noFolder === true) input.noFolder = true;
  if (record.draft !== undefined) {
    const draft = record.draft as string;
    if (!isIdShape(draft)) throw bad('Field "draft" is not a draft id.');
    input.draft = draft;
  }
  if (record.shownMode !== undefined) {
    const shown = record.shownMode;
    input.shownMode = shown === 'auto' || shown === 'bypass' ? shown : 'ask';
  }
  const attachments = attachmentsOf(record.attachments, input.text);
  if (attachments !== undefined) input.attachments = attachments;
  return input;
}

function attachmentsOf(value: unknown, text: string): AttachmentInput[] | undefined {
  return value === undefined ? undefined : checkAttachments(value as unknown[], text);
}

export interface PromptInput {
  text: string;
  attachments?: AttachmentInput[];
  plan?: boolean;
  /** While the conversation is busy the message joins its queue (`queue`), or goes to the running answer (`now`). */
  whenBusy?: 'queue' | 'now';
  /** The message is a view's Button, Option or Fix: its sent mark and its hidden note. */
  uiEvent?: UiEvent;
}

const UI_INDEX_MAX = 0xffff_ffff;
const UI_KEY_MAX = 64;
const UI_NAME_MAX = 256;
const UI_CLIENT_MAX = 64;
/** Characters of an input's value as JSON at most. */
const UI_VALUE_MAX_CHARS = 64 * 1024;

function uiIndex(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= UI_INDEX_MAX;
}

function uiText(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.length <= max;
}

/** `{entry, ordinal, key, node, kind}`: a Button or an Option of a fence (`send`), or Fix of a broken one (`fix`). */
export function uiEventInput(value: unknown): UiEvent {
  const shape = bad('Field "uiEvent" must be {entry, ordinal, key, node, kind}.');
  if (!isPlainObject(value) || !hasExactKeys(value, ['entry', 'ordinal', 'key', 'node', 'kind'])) throw shape;
  const { entry, ordinal, key, node, kind } = value;
  if (!uiIndex(entry) || !uiIndex(ordinal) || !uiText(key, UI_KEY_MAX) || !uiText(node, UI_NODE_ID_MAX)) throw shape;
  if (kind !== 'send' && kind !== 'fix') throw shape;
  return { entry, ordinal, key, node, kind };
}

/** `{entry, ordinal, key}`: one fence, by the key the client holds. */
export function uiFenceInput(body: unknown): UiFenceRef {
  const shape = bad('The body must be {entry, ordinal, key}.');
  if (!isPlainObject(body) || !hasExactKeys(body, ['entry', 'ordinal', 'key'])) throw shape;
  const { entry, ordinal, key } = body;
  if (!uiIndex(entry) || !uiIndex(ordinal) || !uiText(key, UI_KEY_MAX)) throw shape;
  return { entry, ordinal, key };
}

/**
 * `{entry, ordinal, key, name, value, client, n}`: a bound control moved. The shape only: the engine checks the value
 * against the control that binds `name`, and the client and its count.
 */
export function uiInputInput(body: unknown): UiInput {
  const shape = bad('The body must be {entry, ordinal, key, name, value, client, n}.');
  if (!isPlainObject(body) || !hasExactKeys(body, ['entry', 'ordinal', 'key', 'name', 'value', 'client', 'n'])) {
    throw shape;
  }
  const { entry, ordinal, key, name, value, client, n } = body;
  if (!uiIndex(entry) || !uiIndex(ordinal) || !uiText(key, UI_KEY_MAX) || !uiText(name, UI_NAME_MAX)) throw shape;
  if (!uiText(client, UI_CLIENT_MAX) || typeof n !== 'number' || !Number.isFinite(n)) throw shape;
  const json = JSON.stringify(value) as string | undefined;
  if (json === undefined) throw shape;
  if (json.length > UI_VALUE_MAX_CHARS) throw bad('Field "value" is too long.');
  return { entry, ordinal, key, name, value: value as UiValue, client, n };
}

/** `plan` is Work only: the service refuses it for a Chat conversation. */
export function promptInput(body: unknown): PromptInput {
  let rest = body;
  let uiEvent: UiEvent | undefined;
  if (isPlainObject(body) && Object.hasOwn(body, 'uiEvent')) {
    const { uiEvent: raw, ...others } = body;
    uiEvent = uiEventInput(raw);
    rest = others;
  }
  const record = exactBody(rest, { text: 'string', attachments: 'array', plan: 'boolean', whenBusy: 'string' }, [
    'text',
  ]);
  const whenBusy = record.whenBusy;
  if (whenBusy !== undefined && whenBusy !== 'queue' && whenBusy !== 'now') {
    throw bad('Field "whenBusy" must be "queue" or "now".');
  }
  const text = checkText(record.text as string);
  const attachments = attachmentsOf(record.attachments, text);
  return {
    text,
    ...(attachments === undefined ? {} : { attachments }),
    ...(record.plan === undefined ? {} : { plan: record.plan as boolean }),
    ...(whenBusy === undefined ? {} : { whenBusy }),
    ...(uiEvent === undefined ? {} : { uiEvent }),
  };
}

export interface PdfStageInput {
  /** Null opens a new stage with page 1. */
  stage: string | null;
  page: number;
  pages: number;
  /** The page's JPEG bytes. */
  data: Buffer;
}

/**
 * `POST /api/chat/pdf-stage`: exactly `{stage, page, pages, data}`; `stage` a stage id, or null with `page` 1; `page`
 * from 1 to `pages`, `pages` at most {@link PDF_TOOL_MAX_PAGES}; `data` one page as a PDF item carries it. Any
 * failure is `attachment-refused`.
 */
export function pdfStageInput(body: unknown): PdfStageInput {
  const refused = chatRouteError('attachment-refused');
  if (!isPlainObject(body) || !hasExactKeys(body, ['stage', 'page', 'pages', 'data'])) throw refused;
  const { stage, page, pages, data } = body;
  if (stage !== null && (typeof stage !== 'string' || !isStageId(stage))) throw refused;
  if (!isPageCount(pages) || !isPageCount(page) || page > pages || (stage === null && page !== 1)) throw refused;
  if (!isPageData(data)) throw refused;
  return { stage, page, pages, data: Buffer.from(data, 'base64') };
}

/** `:stage` of a stage route. */
export function stageParam(value: string | undefined): string {
  if (value === undefined || !isStageId(value)) throw bad('Not a stage id.');
  return value;
}

const UPLOAD_CHUNK_MAX_CHARS = Math.ceil(UPLOAD_CHUNK_MAX_BYTES / 3) * 4;

/**
 * `PUT /api/chat/work/uploads/:upload`: exactly `{name, bytes, offset, data}`; `bytes` the whole size, at most
 * {@link UPLOAD_MAX_BYTES}; `data` 1 to {@link UPLOAD_CHUNK_MAX_BYTES} bytes as padded base64 with no whitespace, inside
 * the file. Any failure is `attachment-refused`.
 */
export function uploadChunkInput(body: unknown): UploadChunk {
  const refused = chatRouteError('attachment-refused');
  if (!isPlainObject(body) || !hasExactKeys(body, ['name', 'bytes', 'offset', 'data'])) throw refused;
  const { name, bytes, offset, data } = body;
  if (!checkName(name) || !wellFormed(name) || !isFileSize(bytes) || !isFileSize(offset)) throw refused;
  if (bytes > UPLOAD_MAX_BYTES || typeof data !== 'string' || data.length > UPLOAD_CHUNK_MAX_CHARS) throw refused;
  if (!isBase64(data)) throw refused;
  const size = base64Bytes(data);
  if (size === 0 || size > UPLOAD_CHUNK_MAX_BYTES || data.length !== Math.ceil(size / 3) * 4) throw refused;
  if (offset + size > bytes) throw refused;
  return { name, bytes, offset, data: Buffer.from(data, 'base64') };
}

/** `:upload` of an upload route: an id the phone made, used as a file name. */
export function uploadParam(value: string | undefined): string {
  if (value === undefined || !isIdShape(value)) throw bad('Not an upload id.');
  return value;
}

/** `POST …/:id/pdf-read`: exactly `{pdf}`, the id of a PDF the tool reads. */
export function pdfReadInput(body: unknown): { pdf: string } {
  const record = exactBody(body, { pdf: 'string' }, ['pdf']);
  const pdf = record.pdf as string;
  if (pdfIdPages(pdf) === null) throw bad('Field "pdf" is not a PDF id.');
  return { pdf };
}

/** `POST …/queue/:qid/send`: exactly `{how: "now"}`. */
export function queueSendInput(body: unknown): { how: 'now' } {
  const record = exactBody(body, { how: 'string' }, ['how']);
  if (record.how !== 'now') throw bad('Field "how" must be "now".');
  return { how: 'now' };
}

/**
 * `{text}`: a message to a subagent, 1 to 100,000 characters, not blank. A slash is plain text there: it never runs
 * a command. The agent's own byte limit is the host's to answer.
 */
export function subagentMessageInput(body: unknown): { text: string } {
  const record = exactBody(body, { text: 'string' }, ['text']);
  const text = record.text as string;
  if (text.trim() === '') throw bad('The message is empty.');
  if (text.length > MAX_TEXT_CHARS) throw new ApiError('E_PAYLOAD_TOO_LARGE', 'Too long. 100,000 characters at most.');
  return { text };
}

/** `{window}`: the id the page made for its window, which names the window's Agent views. */
export function agentWatchInput(body: unknown): { window: string } {
  const record = exactBody(body, { window: 'string' }, ['window']);
  const window = record.window as string;
  if (!isIdShape(window)) throw bad('Field "window" is not a window id.');
  return { window };
}

/** `?window=<id>`: the same id, when the view closes. */
export function agentWatchQuery(query: URLSearchParams): { window: string } {
  const window = query.get('window');
  if (window === null || !isIdShape(window)) throw bad('Query "window" must be a window id.');
  return { window };
}

/** A rewind plan's token: what the plan route sent, at most this long. */
const MAX_REWIND_TOKEN_CHARS = 64;

/** `{entry, ts}`: the index of a message among the conversation's entries as the page holds them, and its time. */
export function rewindPlanInput(body: unknown): { entry: number; ts: number } {
  const record = exactBody(body, { entry: 'number', ts: 'number' }, ['entry', 'ts']);
  const entry = record.entry as number;
  if (!Number.isSafeInteger(entry) || entry < 0) throw bad('Field "entry" must be an entry index.');
  const ts = record.ts as number;
  if (!Number.isFinite(ts)) throw bad('Field "ts" must be the time of the entry.');
  return { entry, ts };
}

/**
 * `{}` or `{entry, ts}`: Fork; with `entry`, the message whose answer the copy ends with (its index among the page's
 * entries) and `ts`, its time.
 */
export function forkInput(body: unknown): { at?: { entry: number; ts: number } } {
  const record = exactBody(body, { entry: 'number', ts: 'number' }, []);
  if (record.entry === undefined && record.ts === undefined) return {};
  return { at: rewindPlanInput(record) };
}

/** `{action}`: a press on the goal strip. */
export function goalInput(body: unknown): { action: GoalAction } {
  const record = exactBody(body, { action: 'string' }, ['action']);
  const action = record.action;
  if (action !== 'pause' && action !== 'resume' && action !== 'clear')
    throw bad('Field "action" must be "pause", "resume" or "clear".');
  return { action };
}

export interface RewindInput {
  token: string;
  mode: RewindMode;
}

/** `{token, mode}`: the plan's token and what to rewind: the conversation and the files, the conversation, the files. */
export function rewindInput(body: unknown): RewindInput {
  const record = exactBody(body, { token: 'string', mode: 'string' }, ['token', 'mode']);
  const token = record.token as string;
  if (token === '' || token.length > MAX_REWIND_TOKEN_CHARS) throw bad('Field "token" is not a rewind token.');
  const mode = record.mode;
  if (mode !== 'all' && mode !== 'conversation' && mode !== 'files')
    throw bad('Field "mode" must be "all", "conversation" or "files".');
  return { token, mode };
}

export type QueuePatchInput = { text: string } | { editing: boolean };

/** Exactly one of `{text}` (the row's new text, under the message text law) or `{editing}`. */
export function queuePatchInput(body: unknown): QueuePatchInput {
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'editing')) {
    const record = exactBody(body, { editing: 'boolean' }, ['editing']);
    return { editing: record.editing as boolean };
  }
  const record = exactBody(body, { text: 'string' }, ['text']);
  return { text: checkText(record.text as string) };
}

export type InteractionAnswerInput =
  | { optionId: string; note?: string }
  /** Chat: a web card's answer. `always` also turns the Gmail setting "Ask before web search" off. */
  | { web: 'allow' | 'always' | 'deny' }
  /** A browser card's answer: allow the call (an `act` card: the site for the rest of the turn), or deny it. */
  | { browser: 'allow' | 'deny' }
  /** "Never allow" on a command card: the scope of words the card offered. */
  | { never: 'short' | 'exact' }
  | { decision: 'approved' | 'rejected'; feedback?: string }
  | QuestionAnswerInput
  | McpAnswerInput;

/** The option a note rides on: the agent reads a note only with a deny-once answer. */
const NOTE_OPTION_ID = 'reject-once';

/**
 * A question card's answer: per question, null or `{picks, other?}` with option indexes (each once) and the user's own
 * text. The host checks the indexes against the card.
 */
function questionAnswers(value: unknown[]): Array<{ picks: number[]; other?: string } | null> {
  if (value.length === 0 || value.length > QUESTIONS_MAX) throw bad('Field "answers" must list each question.');
  return value.map((item) => {
    if (item === null) return null;
    const record = exactBody(item, { picks: 'array', other: 'string' }, ['picks']);
    const picks = record.picks as unknown[];
    if (picks.length > OPTIONS_MAX) throw bad('Too many picks.');
    const seen = new Set<number>();
    for (const pick of picks) {
      if (typeof pick !== 'number' || !Number.isInteger(pick) || pick < 0 || pick >= OPTIONS_MAX || seen.has(pick)) {
        throw bad('A pick is not an option.');
      }
      seen.add(pick);
    }
    if (record.other === undefined) return { picks: picks as number[] };
    const other = record.other as string;
    if (other.length > MAX_FEEDBACK_CHARS) throw bad('Field "other" is too long.');
    if (!wellFormed(other)) throw bad('Field "other" is not text.');
    return { picks: picks as number[], other };
  });
}

function isIndex(value: unknown, max: number): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value < max;
}

/**
 * An MCP form's values, one per shown field: text, a switch, an option index, option indexes (each once), or null.
 * The host checks them against the form. No error names a value.
 */
function mcpValues(value: unknown[]): McpValue[] {
  if (value.length > FIELDS_MAX) throw bad('Too many values.');
  return value.map((item) => {
    if (item === null || typeof item === 'boolean') return item;
    if (typeof item === 'string') {
      if (item.length > VALUE_MAX_CHARS) throw bad('A value is too long.');
      if (!wellFormed(item)) throw bad('A value is not text.');
      return item;
    }
    if (isIndex(item, MCP_OPTIONS_MAX)) return item;
    if (!Array.isArray(item) || item.length > MCP_OPTIONS_MAX) throw bad('A value is not a value of the form.');
    const seen = new Set<number>();
    for (const pick of item) {
      if (!isIndex(pick, MCP_OPTIONS_MAX) || seen.has(pick)) throw bad('A pick is not an option.');
      seen.add(pick);
    }
    return item as number[];
  });
}

export function interactionInput(body: unknown): InteractionAnswerInput {
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'never')) {
    const record = exactBody(body, { never: 'string' }, ['never']);
    if (record.never !== 'short' && record.never !== 'exact') throw bad('Field "never" must be "short" or "exact".');
    return { never: record.never };
  }
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'web')) {
    const record = exactBody(body, { web: 'string' }, ['web']);
    if (record.web !== 'allow' && record.web !== 'always' && record.web !== 'deny') {
      throw bad('Field "web" must be "allow", "always" or "deny".');
    }
    return { web: record.web };
  }
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'browser')) {
    const record = exactBody(body, { browser: 'string' }, ['browser']);
    if (record.browser !== 'allow' && record.browser !== 'deny')
      throw bad('Field "browser" must be "allow" or "deny".');
    return { browser: record.browser };
  }
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'mcp')) {
    const record = exactBody(body, { mcp: 'string', values: 'array' }, ['mcp']);
    if (record.mcp === 'decline') {
      if (record.values !== undefined) throw bad('A decline sends no values.');
      return { mcp: 'decline' };
    }
    if (record.mcp !== 'accept') throw bad('Field "mcp" must be "accept" or "decline".');
    return { mcp: 'accept', values: mcpValues((record.values as unknown[] | undefined) ?? []) };
  }
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'reply')) {
    const record = exactBody(body, { reply: 'string', answers: 'array' }, ['reply']);
    const reply = record.reply;
    if (reply === 'skip') {
      if (record.answers !== undefined) throw bad('A skip sends no answers.');
      return { reply };
    }
    if (reply !== 'discuss' && reply !== 'plan-now') {
      throw bad('Field "reply" must be "skip", "discuss" or "plan-now".');
    }
    if (record.answers === undefined) return { reply };
    return { reply, answers: questionAnswers(record.answers as unknown[]) };
  }
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'answers')) {
    const record = exactBody(body, { answers: 'array' }, ['answers']);
    return { answers: questionAnswers(record.answers as unknown[]) };
  }
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'optionId')) {
    const record = exactBody(body, { optionId: 'string', note: 'string' }, ['optionId']);
    const optionId = record.optionId as string;
    if (optionId === '' || optionId.length > MAX_ID_CHARS) throw bad('Field "optionId" is not an option id.');
    if (record.note === undefined) return { optionId };
    const note = record.note as string;
    if (optionId !== NOTE_OPTION_ID) throw bad('A note goes only with "reject-once".');
    if (note.length > MAX_FEEDBACK_CHARS) throw bad('Field "note" is too long.');
    if (!wellFormed(note)) throw bad('Field "note" is not text.');
    return { optionId, note };
  }
  const record = exactBody(body, { decision: 'string', feedback: 'string' }, ['decision']);
  if (record.decision !== 'approved' && record.decision !== 'rejected') {
    throw bad('Field "decision" must be "approved" or "rejected".');
  }
  const answer: InteractionAnswerInput = { decision: record.decision };
  if (record.feedback !== undefined) {
    const feedback = record.feedback as string;
    if (feedback.length > MAX_FEEDBACK_CHARS) throw bad('Field "feedback" is too long.');
    answer.feedback = feedback;
  }
  return answer;
}

export type PatchConversationInput =
  | { title: unknown }
  | { modelId: string }
  | { thinking: ThinkingLevel }
  | { perfMetrics: boolean };

function checkThinking(value: unknown): ThinkingLevel {
  if (!isThinkingLevel(value)) throw bad(`Field "thinking" must be one of ${THINKING_LEVELS.join(', ')}.`);
  return value;
}

/** Exactly one of `{title}`, `{modelId}`, `{thinking}` or `{perfMetrics}`. The title is checked by the rename rule of the session writer. */
export function patchConversationInput(body: unknown): PatchConversationInput {
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'modelId')) {
    const record = exactBody(body, { modelId: 'string' }, ['modelId']);
    return { modelId: checkModelId(record.modelId as string) };
  }
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'thinking')) {
    const record = exactBody(body, { thinking: 'string' }, ['thinking']);
    return { thinking: checkThinking(record.thinking) };
  }
  if (typeof body === 'object' && body !== null && Object.hasOwn(body, 'perfMetrics')) {
    const record = exactBody(body, { perfMetrics: 'boolean' }, ['perfMetrics']);
    return { perfMetrics: record.perfMetrics as boolean };
  }
  const record = exactBody(body, { title: 'string' }, ['title']);
  return { title: record.title };
}

/**
 * `{mode, up}` exactly: the permission mode of a Work conversation, one of `ask`, `auto`, `bypass`, and whether the
 * page sends it as a move up. Only the page's confirm sends `up: true`; without it no request moves the mode up.
 */
/** `temp`: the temp folder the confirm named, at most 4096 characters. */
export function permissionModeInput(body: unknown): { mode: PermissionMode; up: boolean; temp: string | null } {
  const record = exactBody(body, { mode: 'string', up: 'boolean', temp: 'string' }, ['mode', 'up']);
  const mode = record.mode;
  if (mode !== 'ask' && mode !== 'auto' && mode !== 'bypass') {
    throw bad('Field "mode" must be "ask", "auto" or "bypass".');
  }
  const temp = record.temp === undefined ? null : (record.temp as string);
  if (temp !== null && (temp === '' || temp.length > 4096)) throw bad('Field "temp" must be a path.');
  return { mode, up: record.up as boolean, temp };
}

export interface DraftPermissionModeInput {
  mode: PermissionMode;
  up: boolean;
  /** The place the confirm named, required with `up: true`: a folder, or null for no folder. Null with `up: false`. */
  cwd: string | null;
  temp: string | null;
}

/**
 * `{mode, up, cwd?, noFolder?, temp?}` exactly: the mode picked on the New Work screen. A move up names its folder or
 * `noFolder: true`, never both; a move down names neither.
 */
export function draftPermissionModeInput(body: unknown): DraftPermissionModeInput {
  const record = exactBody(
    body,
    { mode: 'string', up: 'boolean', cwd: 'string', noFolder: 'boolean', temp: 'string' },
    ['mode', 'up'],
  );
  const { mode, up, temp } = permissionModeInput({
    mode: record.mode,
    up: record.up,
    ...(record.temp === undefined ? {} : { temp: record.temp }),
  });
  const cwd = record.cwd === undefined ? null : (record.cwd as string);
  const none = record.noFolder !== undefined;
  if (none && record.noFolder !== true) throw bad('Field "noFolder" must be true.');
  if (!up && (cwd !== null || none || temp !== null)) throw bad('A move down names no folder.');
  if (up && cwd !== null && none) throw bad(PLACE_TWICE);
  if (up && !none && (cwd === null || cwd === '' || cwd.length > MAX_CWD_CHARS)) {
    throw bad('Field "cwd" must be a path.');
  }
  return { mode, up, cwd, temp };
}

function folderQuery(query: URLSearchParams): string {
  const cwd = query.get('cwd');
  if (cwd === null || cwd === '' || cwd.length > MAX_CWD_CHARS) throw chatRouteError('cwd-invalid');
  return cwd;
}

/** `?cwd=<path>` or `?noFolder=1` (null): the place whose hooks the draft confirm names. */
export function workHooksQuery(query: URLSearchParams): string | null {
  const none = query.get('noFolder');
  if (none === null) return folderQuery(query);
  if (none !== '1') throw bad('Query "noFolder" must be 1.');
  if (query.has('cwd')) throw bad(PLACE_TWICE);
  return null;
}

/** `?cwd=<path>`: the folder whose branch the New screen's tray shows. */
export function workGitQuery(query: URLSearchParams): string {
  return folderQuery(query);
}

/** `?path=<path>`, once: the folder or file a message would attach. Its text is checked by the reply, not here. */
export function attachPathQuery(query: URLSearchParams): string {
  const paths = query.getAll('path');
  if (paths.length !== 1) throw bad('Query "path" is required once.');
  for (const key of query.keys()) if (key !== 'path') throw bad(`Unknown query "${fieldName(key)}".`);
  return paths[0]!;
}

const MAX_BRANCH_CHARS = 1_024;

/** `POST /api/chat/work/git/switch`: exactly `{cwd, branch}`. */
export function workSwitchInput(body: unknown): { cwd: string; branch: string } {
  const record = exactBody(body, { cwd: 'string', branch: 'string' }, ['cwd', 'branch']);
  const cwd = record.cwd as string;
  const branch = record.branch as string;
  if (cwd === '' || cwd.length > MAX_CWD_CHARS) throw chatRouteError('cwd-invalid');
  if (branch === '' || branch.length > MAX_BRANCH_CHARS) throw bad('Field "branch" must be 1 to 1,024 characters.');
  return { cwd, branch };
}

export interface AgentActionInput {
  action: 'restart' | 'install';
  mode?: ChatMode;
}

export function agentActionInput(body: unknown): AgentActionInput {
  const record = exactBody(body, { action: 'string', mode: 'string' }, ['action']);
  if (record.action !== 'restart' && record.action !== 'install') {
    throw bad('Field "action" must be "restart" or "install".');
  }
  const input: AgentActionInput = { action: record.action };
  if (record.mode !== undefined) input.mode = record.mode === 'personal' ? 'personal' : checkMode(record.mode);
  return input;
}

/** `?mode=chat|work`, required. */
export function modeQuery(query: URLSearchParams): ListedMode {
  return checkMode(query.get('mode'));
}

/** A route `:id` / `:iid`: a session or interaction id shape, else it names nothing this service knows. */
export function idParam(value: string | undefined): string {
  if (value === undefined || !isIdShape(value)) throw ApiError.notFound('No such conversation.');
  return value;
}

/** A queued row id from the path; another shape is 404 like a row that is gone. */
export function queueRowParam(value: string | undefined): string {
  if (value === undefined || !isIdShape(value)) throw ApiError.notFound('No such queued message.');
  return value;
}

/** A background task id from the path; another shape is 404 like a task that is not live. */
export function taskParam(value: string | undefined): string {
  if (value === undefined || !isIdShape(value)) throw ApiError.notFound('No such task.');
  return value;
}

/** A subagent's child session id from the path; another shape is 404 like a subagent that ended. */
export function subagentParam(value: string | undefined): string {
  if (value === undefined || !isIdShape(value)) throw ApiError.notFound('No such subagent.');
  return value;
}

/** A schedule id from the path; another shape is 404 like a schedule that is gone. */
export function scheduleParam(value: string | undefined): string {
  if (value === undefined || !isIdShape(value)) throw ApiError.notFound('No such schedule.');
  return value;
}

/** A never-allow rule id from the path; another shape is 404 like a rule that is gone. */
export function ruleParam(value: string | undefined): string {
  if (value === undefined || !isIdShape(value)) throw ApiError.notFound('No such rule.');
  return value;
}

/** A workflow run id from the path; another shape is 404 like an unknown run. */
export function runParam(value: string | undefined): string {
  if (value === undefined || !isIdShape(value)) throw ApiError.notFound('No such run.');
  return value;
}

/** The form of every id in a route: 1 to 128 of `A-Z a-z 0-9 - _`. */
export function isIdShape(value: string): boolean {
  if (value === '' || value.length > MAX_ID_CHARS) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const ok =
      (c >= 0x30 && c <= 0x39) || (c >= 0x41 && c <= 0x5a) || (c >= 0x61 && c <= 0x7a) || c === 0x2d || c === 0x5f;
    if (!ok) return false;
  }
  return true;
}

/** A route with no body: anything sent is refused. */
export function noBody(body: unknown): void {
  if (body === null || body === undefined) return;
  if (typeof body === 'object' && !Array.isArray(body) && Object.keys(body).length === 0) return;
  throw bad('This request takes no body.');
}

/** A provider route `:id`: one of the four providers, else it names nothing. */
export function providerIdParam(value: string | undefined): ProviderId {
  if (!isProviderId(value)) throw ApiError.notFound('No such provider.');
  return value;
}

/** `{key}`: the format is checked by the providers service, and no error text ever quotes it. */
export function providerKeyInput(body: unknown): { key: string } {
  const record = exactBody(body, { key: 'string' }, ['key']);
  return { key: record.key as string };
}

/**
 * A change to the Work settings, one field at a time: `up` is the confirm's answer to a raise of
 * `defaultPermissionMode`, `temp` the temp folder its Auto text named.
 */
export interface WorkSettingsPatch {
  claudeCode?: boolean;
  defaultPermissionMode?: PermissionMode;
  maxAnswerTokens?: number;
  /** The limit of one base model (null: Auto). */
  autoCompactTokens?: { base: string; tokens: number | null };
  up?: boolean;
  temp?: string;
}

/**
 * `PUT /api/chat/work/settings`: `{claudeCode}`, `{defaultPermissionMode, up?, temp?}`, `{maxAnswerTokens}` or
 * `{autoCompactTokens: {<base>: tokens | null}}`, exactly one; `up` and `temp` only with `defaultPermissionMode`.
 */
export function workSettingsInput(body: unknown): WorkSettingsPatch {
  const record = exactBody(
    body,
    {
      claudeCode: 'boolean',
      defaultPermissionMode: 'string',
      maxAnswerTokens: 'number',
      autoCompactTokens: 'object',
      up: 'boolean',
      temp: 'string',
    },
    [],
  );
  const { claudeCode, defaultPermissionMode: mode, maxAnswerTokens, autoCompactTokens } = record;
  if ([claudeCode, mode, maxAnswerTokens, autoCompactTokens].filter((value) => value !== undefined).length !== 1) {
    throw bad('Name one setting: "claudeCode", "defaultPermissionMode", "maxAnswerTokens" or "autoCompactTokens".');
  }
  if (mode === undefined && (record.up !== undefined || record.temp !== undefined)) {
    throw bad('Fields "up" and "temp" go with "defaultPermissionMode".');
  }
  if (claudeCode !== undefined) return { claudeCode: claudeCode as boolean, up: false };
  if (maxAnswerTokens !== undefined) {
    if (!isAnswerTokens(maxAnswerTokens)) {
      throw bad(`Field "maxAnswerTokens" must be a whole number from ${ANSWER_TOKENS_MIN} to ${ANSWER_TOKENS_MAX}.`);
    }
    return { maxAnswerTokens };
  }
  if (autoCompactTokens !== undefined) {
    const [limit, ...more] = Object.entries(autoCompactTokens as Record<string, unknown>);
    if (limit === undefined || more.length > 0 || !isAutoCompactName(limit[0])) {
      throw bad('Field "autoCompactTokens" must name one model.');
    }
    const [base, tokens] = limit;
    if (tokens !== null && !isAutoCompactTokens(tokens)) {
      throw bad(
        `The limit in "autoCompactTokens" must be null or a whole number from ${AUTO_COMPACT_MIN} to ${AUTO_COMPACT_MAX}.`,
      );
    }
    return { autoCompactTokens: { base, tokens } };
  }
  if (mode !== 'ask' && mode !== 'auto' && mode !== 'bypass') {
    throw bad('Field "defaultPermissionMode" must be "ask", "auto" or "bypass".');
  }
  const patch: WorkSettingsPatch = { defaultPermissionMode: mode, up: record.up === true };
  if (record.temp !== undefined) {
    const temp = record.temp as string;
    if (temp === '' || temp.length > 4096) throw bad('Field "temp" must be a path.');
    patch.temp = temp;
  }
  return patch;
}

/** `{search?, firecrawl?}`, at least one; `search` is a search provider id or null. */
export function providerSelectionInput(body: unknown): ProviderSelectionInput {
  if (typeof body !== 'object' || body === null || Array.isArray(body)) throw bad('The body must be an object.');
  const record = body as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    if (key !== 'search' && key !== 'firecrawl') throw bad(`Unknown field "${fieldName(key)}".`);
  }
  const input: ProviderSelectionInput = {};
  if (Object.hasOwn(record, 'search')) {
    if (record.search !== null && !isSearchProviderId(record.search)) {
      throw bad('Field "search" must be "duckduckgo", "exa", "deepseek", "brave" or null.');
    }
    input.search = record.search;
  }
  if (Object.hasOwn(record, 'firecrawl')) {
    if (typeof record.firecrawl !== 'boolean') throw bad('Field "firecrawl" has the wrong type.');
    input.firecrawl = record.firecrawl;
  }
  if (input.search === undefined && input.firecrawl === undefined)
    throw bad('Field "search" or "firecrawl" is required.');
  return input;
}

/** An account address in a Gmail body: a string of at most 320 characters; the service checks it names an account. */
function gmailAccountField(value: unknown): string {
  if (typeof value !== 'string' || value.trim() === '' || value.length > 320)
    throw bad('Field "account" is not an account.');
  return value;
}

/** `POST /api/gmail/connect`: no body (Add), or `{account}` (sign that account in again). */
export function gmailConnectInput(body: unknown): GmailConnectInput {
  if (body === undefined || body === null) return {};
  const record = exactBody(body, { account: 'string' }, []);
  return Object.hasOwn(record, 'account') ? { account: gmailAccountField(record.account) } : {};
}

/** `POST /api/gmail/disconnect`: `{account}` disconnects it; no body only finishes the pending Disconnects. */
export function gmailDisconnectInput(body: unknown): GmailDisconnectInput {
  if (body === undefined || body === null) return {};
  const record = exactBody(body, { account: 'string' }, []);
  return Object.hasOwn(record, 'account') ? { account: gmailAccountField(record.account) } : {};
}

/** `POST /api/gmail/allow-send`: `{account}`. */
export function gmailAccountInput(body: unknown): GmailAccountInput {
  const record = exactBody(body, { account: 'string' }, ['account']);
  return { account: gmailAccountField(record.account) };
}

/**
 * `PUT /api/gmail/switches`: `{account?, useInChat?, useInWork?, askBeforeWeb?}`, each switch a boolean, at least one
 * switch.
 */
export function gmailSwitchesInput(body: unknown): GmailSwitchesInput {
  const record = exactBody(
    body,
    { account: 'string', useInChat: 'boolean', useInWork: 'boolean', askBeforeWeb: 'boolean' },
    [],
  );
  const input: GmailSwitchesInput = {};
  if (Object.hasOwn(record, 'account')) input.account = gmailAccountField(record.account);
  if (Object.hasOwn(record, 'useInChat')) input.useInChat = record.useInChat as boolean;
  if (Object.hasOwn(record, 'useInWork')) input.useInWork = record.useInWork as boolean;
  if (Object.hasOwn(record, 'askBeforeWeb')) input.askBeforeWeb = record.askBeforeWeb as boolean;
  if (input.useInChat === undefined && input.useInWork === undefined && input.askBeforeWeb === undefined) {
    throw bad('Field "useInChat", "useInWork" or "askBeforeWeb" is required.');
  }
  return input;
}

const GMAIL_FIELD_MAX = 2_000;
const GMAIL_BODY_MAX = 100_000;

/**
 * `POST …/drafts/:call/send`: `{account, to, cc?, subject, body, threadId?}`; the account and the addresses are
 * checked by the Gmail service.
 */
export function gmailSendInput(body: unknown): GmailSendInput {
  const record = exactBody(
    body,
    { account: 'string', to: 'string', cc: 'string', subject: 'string', body: 'string', threadId: 'string' },
    ['account', 'to', 'subject', 'body'],
  );
  const account = gmailAccountField(record.account);
  const to = record.to as string;
  const subject = record.subject as string;
  const text = record.body as string;
  if (to.trim() === '') throw bad('Field "to" is empty.');
  if (to.length > GMAIL_FIELD_MAX || subject.length > GMAIL_FIELD_MAX) throw bad('A field is too long.');
  if (text.length > GMAIL_BODY_MAX) throw new ApiError('E_PAYLOAD_TOO_LARGE', 'Too long. 100,000 characters at most.');
  const input: GmailSendInput = { account, to, subject, body: text };
  if (Object.hasOwn(record, 'cc')) {
    const cc = record.cc as string;
    if (cc.length > GMAIL_FIELD_MAX) throw bad('A field is too long.');
    input.cc = cc;
  }
  if (Object.hasOwn(record, 'threadId') && (record.threadId as string) !== '')
    input.threadId = record.threadId as string;
  return input;
}

/** A Gmail draft route's `:id` and `:call`: a conversation id and a tool call id, else they name nothing. */
export function gmailDraftParams(id: string | undefined, call: string | undefined): { id: string; call: string } {
  if (id === undefined || !safeId(id)) throw ApiError.notFound('No such conversation.');
  if (call === undefined || !isCallId(call)) throw ApiError.notFound('No such draft.');
  return { id, call };
}

/** A conversation id that can name a file, else it names nothing. */
export function gmailConversationParam(id: string | undefined): string {
  if (id === undefined || !safeId(id)) throw ApiError.notFound('No such conversation.');
  return id;
}

function hasControlChars(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 0x20 || c === 0x7f) return true;
  }
  return false;
}

function isAsciiDigits(text: string): boolean {
  if (text === '') return false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 0x30 || c > 0x39) return false;
  }
  return true;
}

/**
 * `PUT /api/imessage/switches`: `{useInChat?, useInWork?, askBeforeWeb?}`, each switch a boolean, at least one switch.
 */
export function imessageSwitchesInput(body: unknown): IMessageSwitchesInput {
  const record = exactBody(body, { useInChat: 'boolean', useInWork: 'boolean', askBeforeWeb: 'boolean' }, []);
  const input: IMessageSwitchesInput = {};
  if (Object.hasOwn(record, 'useInChat')) input.useInChat = record.useInChat as boolean;
  if (Object.hasOwn(record, 'useInWork')) input.useInWork = record.useInWork as boolean;
  if (Object.hasOwn(record, 'askBeforeWeb')) input.askBeforeWeb = record.askBeforeWeb as boolean;
  if (input.useInChat === undefined && input.useInWork === undefined && input.askBeforeWeb === undefined) {
    throw bad('Field "useInChat", "useInWork" or "askBeforeWeb" is required.');
  }
  return input;
}

const IMESSAGE_RC_KEYS: ReadonlySet<string> = new Set([
  'enabled',
  'mode',
  'selfChatGuid',
  'allowedHandles',
  'triggerPrefix',
  'debounceMs',
  'targetAgent',
]);
const IMESSAGE_HANDLE_MAX = 320;
const IMESSAGE_GUID_MAX = 512;

/**
 * `PUT /api/imessage/remote-control`: updates remote-control fields; at least one known field required.
 */
export function imessageRemoteControlInput(body: unknown): IMessageRemoteControlInput {
  if (!isPlainObject(body)) throw bad('The body must be an object.');
  const keys = Object.keys(body);
  if (keys.length === 0) throw bad('At least one remote-control field is required.');
  for (const key of keys) {
    if (!IMESSAGE_RC_KEYS.has(key)) throw bad(`Unknown field "${fieldName(key)}".`);
  }
  const input: IMessageRemoteControlInput = {};
  if (Object.hasOwn(body, 'enabled')) {
    if (typeof body.enabled !== 'boolean') throw bad('Field "enabled" has the wrong type.');
    input.enabled = body.enabled;
  }
  if (Object.hasOwn(body, 'mode')) {
    if (body.mode !== 'self-only' && body.mode !== 'allowlist') {
      throw bad('Field "mode" must be "self-only" or "allowlist".');
    }
    input.mode = body.mode;
  }
  if (Object.hasOwn(body, 'selfChatGuid')) {
    const val = body.selfChatGuid;
    if (val === null) {
      input.selfChatGuid = null;
    } else if (
      typeof val === 'string' &&
      val.trim() !== '' &&
      val.length <= IMESSAGE_GUID_MAX &&
      wellFormed(val) &&
      !hasControlChars(val)
    ) {
      input.selfChatGuid = val.trim();
    } else {
      throw bad('Field "selfChatGuid" must be a chat guid string or null.');
    }
  }
  if (Object.hasOwn(body, 'allowedHandles')) {
    const val = body.allowedHandles;
    if (!Array.isArray(val)) throw bad('Field "allowedHandles" must be an array.');
    if (val.length > IMESSAGE_ALLOWED_HANDLES_MAX) {
      throw bad(`Field "allowedHandles" may list at most ${IMESSAGE_ALLOWED_HANDLES_MAX} handles.`);
    }
    const handles: string[] = [];
    for (const item of val as unknown[]) {
      if (
        typeof item !== 'string' ||
        item.trim() === '' ||
        item.length > IMESSAGE_HANDLE_MAX ||
        !wellFormed(item) ||
        hasControlChars(item)
      ) {
        throw bad('Field "allowedHandles" contains an invalid handle.');
      }
      handles.push(item.trim());
    }
    input.allowedHandles = handles;
  }
  if (Object.hasOwn(body, 'triggerPrefix')) {
    const val = body.triggerPrefix;
    if (
      typeof val !== 'string' ||
      val.trim() === '' ||
      val.trim().length > IMESSAGE_TRIGGER_MAX ||
      !wellFormed(val) ||
      hasControlChars(val)
    ) {
      throw bad(`Field "triggerPrefix" must be 1 to ${IMESSAGE_TRIGGER_MAX} printable characters.`);
    }
    input.triggerPrefix = val.trim();
  }
  if (Object.hasOwn(body, 'debounceMs')) {
    const val = body.debounceMs;
    if (
      typeof val !== 'number' ||
      !Number.isInteger(val) ||
      val < IMESSAGE_DEBOUNCE_MIN_MS ||
      val > IMESSAGE_DEBOUNCE_MAX_MS
    ) {
      throw bad(
        `Field "debounceMs" must be a whole number from ${IMESSAGE_DEBOUNCE_MIN_MS} to ${IMESSAGE_DEBOUNCE_MAX_MS}.`,
      );
    }
    input.debounceMs = val;
  }
  if (Object.hasOwn(body, 'targetAgent')) {
    if (body.targetAgent !== 'chat' && body.targetAgent !== 'personal') {
      throw bad('Field "targetAgent" must be "chat" or "personal".');
    }
    input.targetAgent = body.targetAgent;
  }
  return input;
}

/** `POST /api/imessage/permissions/open`: `{pane}`. */
export function imessagePermissionOpenInput(body: unknown): IMessagePermissionOpenInput {
  const record = exactBody(body, { pane: 'string' }, ['pane']);
  const pane = record.pane;
  if (pane !== 'full-disk-access' && pane !== 'automation' && pane !== 'contacts') {
    throw bad('Field "pane" must be "full-disk-access", "automation" or "contacts".');
  }
  return { pane };
}

/** `POST /api/imessage/permissions/prompt`: `{permission}`. */
export function imessagePermissionPromptInput(body: unknown): IMessagePermissionPromptInput {
  const record = exactBody(body, { permission: 'string' }, ['permission']);
  const permission = record.permission;
  if (permission !== 'automation' && permission !== 'contacts') {
    throw bad('Field "permission" must be "automation" or "contacts".');
  }
  return { permission };
}

const IMESSAGE_CHATS_LIMIT_MAX = 500;
const IMESSAGE_CHATS_QUERY_MAX = 500;

/** `GET /api/imessage/chats`: optional `?limit=1..500&query=<text>`. */
export function imessageChatsQuery(query: URLSearchParams): { limit?: number; query?: string } {
  for (const key of query.keys()) {
    if (key !== 'limit' && key !== 'query') throw bad(`Unknown query "${fieldName(key)}".`);
  }
  const out: { limit?: number; query?: string } = {};
  const limits = query.getAll('limit');
  if (limits.length > 1) throw bad('Query "limit" may appear at most once.');
  if (limits.length === 1) {
    const raw = limits[0]!;
    if (raw.length > 9 || !isAsciiDigits(raw)) {
      throw bad(`Query "limit" must be an integer from 1 to ${IMESSAGE_CHATS_LIMIT_MAX}.`);
    }
    const n = Number(raw);
    if (!Number.isInteger(n) || n < 1 || n > IMESSAGE_CHATS_LIMIT_MAX) {
      throw bad(`Query "limit" must be an integer from 1 to ${IMESSAGE_CHATS_LIMIT_MAX}.`);
    }
    out.limit = n;
  }
  const queries = query.getAll('query');
  if (queries.length > 1) throw bad('Query "query" may appear at most once.');
  if (queries.length === 1) {
    const raw = queries[0]!;
    if (raw.length > IMESSAGE_CHATS_QUERY_MAX || !wellFormed(raw) || hasControlChars(raw)) {
      throw bad('Query "query" is invalid.');
    }
    const trimmed = raw.trim();
    if (trimmed !== '') out.query = trimmed;
  }
  return out;
}

const IMESSAGE_SEND_KEYS: ReadonlySet<string> = new Set([
  'target',
  'chatGuid',
  'handle',
  'displayName',
  'text',
  'attachmentPath',
]);
const IMESSAGE_FIELD_MAX = 2_000;
const IMESSAGE_BODY_MAX = 20_000;
const IMESSAGE_ATTACH_PATH_MAX = 4_096;

function optionalNullableText(body: Record<string, unknown>, key: string, max: number): string | null | undefined {
  if (!Object.hasOwn(body, key)) return undefined;
  const val = body[key];
  if (val === null) return null;
  if (typeof val !== 'string') throw bad(`Field "${key}" has the wrong type.`);
  if (val.length > max) throw bad(`Field "${key}" is too long.`);
  if (!wellFormed(val) || hasControlChars(val)) throw bad(`Field "${key}" is not valid text.`);
  return val;
}

/**
 * `POST /api/imessage/conversations/:id/drafts/:call/send`:
 * `{target, chatGuid?, handle?, displayName?, text, attachmentPath?}`.
 */
export function imessageSendInput(body: unknown): IMessageSendInput {
  if (!isPlainObject(body)) throw bad('The body must be an object.');
  for (const key of Object.keys(body)) {
    if (!IMESSAGE_SEND_KEYS.has(key)) throw bad(`Unknown field "${fieldName(key)}".`);
  }
  if (!Object.hasOwn(body, 'target')) throw bad('Field "target" is required.');
  if (!Object.hasOwn(body, 'text')) throw bad('Field "text" is required.');
  const target = body.target;
  const text = body.text;
  if (typeof target !== 'string') throw bad('Field "target" has the wrong type.');
  if (typeof text !== 'string') throw bad('Field "text" has the wrong type.');
  if (!wellFormed(target) || hasControlChars(target)) throw bad('Field "target" is not valid text.');
  if (target.trim() === '') throw bad('Field "target" is empty.');
  if (target.length > IMESSAGE_FIELD_MAX) throw bad('Field "target" is too long.');
  if (!wellFormed(text) || text.includes('\0')) throw bad('Field "text" is not valid text.');
  if (text.length > IMESSAGE_BODY_MAX) {
    throw new ApiError(
      'E_PAYLOAD_TOO_LARGE',
      `Too long. ${IMESSAGE_BODY_MAX.toLocaleString('en-US')} characters at most.`,
    );
  }
  const input: IMessageSendInput = { target, text };
  const chatGuid = optionalNullableText(body, 'chatGuid', IMESSAGE_FIELD_MAX);
  if (chatGuid !== undefined) input.chatGuid = chatGuid;
  const handle = optionalNullableText(body, 'handle', IMESSAGE_FIELD_MAX);
  if (handle !== undefined) input.handle = handle;
  const displayName = optionalNullableText(body, 'displayName', IMESSAGE_FIELD_MAX);
  if (displayName !== undefined) input.displayName = displayName;
  const attachmentPath = optionalNullableText(body, 'attachmentPath', IMESSAGE_ATTACH_PATH_MAX);
  if (attachmentPath !== undefined) input.attachmentPath = attachmentPath;
  return input;
}

/** An iMessage conversation id that can name a file, else it names nothing. */
export function imessageConversationParam(id: string | undefined): string {
  if (id === undefined || !safeId(id)) throw ApiError.notFound('No such conversation.');
  return id;
}

/** An iMessage draft route's `:id` and `:call`: a conversation id and a tool call id, else they name nothing. */
export function imessageDraftParams(id: string | undefined, call: string | undefined): { id: string; call: string } {
  if (id === undefined || !safeId(id)) throw ApiError.notFound('No such conversation.');
  if (call === undefined || !isCallId(call)) throw ApiError.notFound('No such draft.');
  return { id, call };
}
