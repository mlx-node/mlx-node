import { type AgentSessionsReader, DEFAULT_LIST_LIMIT, MAX_LIST_LIMIT } from '../../agent-sessions/reader.js';
import { instantKey } from '../../agent-sessions/summary.js';
import type {
  PromptPictureAnswer,
  SessionDetailResponse,
  SessionListQuery,
  SessionListResponse,
  SessionPictureResponse,
  SessionPromptPicturesResponse,
  SessionRow,
} from '../../agent-sessions/types.js';
import {
  assertSessionIdShape,
  deleteSession,
  renameSession,
  SessionWriteError,
  validateRenameTitle,
} from '../../agent-sessions/writes.js';
import { LIVE_PICTURES_PREFIX, pictureKey, PROMPT_PICTURES_MAX } from '../../chat/attachment-rule.js';
import { workIds } from '../../chat/index-file.js';
import { personalSessionError } from '../../chat/route-errors.js';
import type { ApiRequest, WorkerApiContext } from '../context.js';
import { queryInt, requireBody } from '../context.js';
import { ApiError, failure, type ApiResponse } from '../errors.js';
import { withTracePrefill } from './session-prefill.js';

function toApiError(err: unknown): unknown {
  if (!(err instanceof SessionWriteError)) return err;
  switch (err.kind) {
    case 'bad-request':
      return ApiError.badRequest(err.message);
    case 'not-found':
      return ApiError.notFound(err.message);
    case 'conflict':
      return ApiError.conflict(err.message);
  }
}

function writing<T>(run: () => T): T {
  try {
    return run();
  } catch (err) {
    throw toApiError(err);
  }
}

function newestFirst(a: SessionRow, b: SessionRow): number {
  const d = instantKey(b.lastActiveAt) - instantKey(a.lastActiveAt);
  if (d !== 0) return d;
  return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
}

/** Rows of the user's agent home that the Work index names are Work conversations. */
function tagWork(rows: SessionRow[], work: Set<string>): SessionRow[] {
  return rows.map((row) => (work.has(row.id) ? { ...row, origin: 'work' } : row));
}

/** The first `n` rows of a reader's list, read in pages of the reader's maximum. */
function prefix(reader: AgentSessionsReader, q: SessionListQuery, n: number): SessionListResponse {
  const sessions: SessionRow[] = [];
  let page = reader.list({ ...q, limit: MAX_LIST_LIMIT, offset: 0 });
  const first = page;
  while (true) {
    sessions.push(...page.sessions);
    if (sessions.length >= n || page.sessions.length < MAX_LIST_LIMIT) break;
    page = reader.list({ ...q, limit: MAX_LIST_LIMIT, offset: sessions.length });
  }
  return { sessions: sessions.slice(0, n), total: first.total, cwds: first.cwds };
}

/** Both agent homes, newest first: the user's (terminal and Work sessions) and the Chat agent's. */
export function handleSessionsList(ctx: WorkerApiContext, req: ApiRequest): SessionListResponse {
  const rawLimit = queryInt(req.query, 'limit');
  const rawOffset = queryInt(req.query, 'offset');
  const limit = Math.min(MAX_LIST_LIMIT, Math.max(1, Math.trunc(rawLimit ?? DEFAULT_LIST_LIMIT)));
  const offset = Math.max(0, Math.trunc(rawOffset ?? 0));
  const q: SessionListQuery = { q: req.query.get('q') ?? undefined, cwd: req.query.get('cwd') ?? undefined };
  const main = prefix(ctx.agentSessions, q, offset + limit);
  const chat = prefix(ctx.chatSessions, q, offset + limit);
  const rows = [...tagWork(main.sessions, workIds(ctx.chatIndex())), ...chat.sessions].sort(newestFirst);
  return {
    sessions: rows.slice(offset, offset + limit),
    total: main.total + chat.total,
    cwds: [...new Set([...main.cwds, ...chat.cwds])].sort(),
  };
}

/** The user's agent home first, then the Chat agent home. */
export function handleSessionDetail(ctx: WorkerApiContext, req: ApiRequest): SessionDetailResponse {
  const main = ctx.agentSessions.detail(req.params.id);
  if (main !== null) {
    const detail = workIds(ctx.chatIndex()).has(main.session.id)
      ? { ...main, session: { ...main.session, origin: 'work' as const } }
      : main;
    return withTracePrefill(ctx.dash.sqlite, detail);
  }
  const chat = ctx.chatSessions.detail(req.params.id);
  if (chat === null) throw ApiError.notFound(`Session ${req.params.id} not found`);
  return withTracePrefill(ctx.dash.sqlite, chat);
}

/** The pattern of the read of one session of Personal. Only the Chat service asks it; a page never does. */
export const PERSONAL_SESSION_ROUTE = 'GET /api/sessions/:id/personal';

export function handlePersonalSessionDetail(ctx: WorkerApiContext, req: ApiRequest): SessionDetailResponse {
  const detail = ctx.personalSessions.detail(req.params.id);
  if (detail === null) throw ApiError.notFound(`Session ${req.params.id} not found`);
  return detail;
}

/** 409 for a session of Personal: only Personal's own routes change it. */
export function refusePersonalSession(ctx: WorkerApiContext, id: string): void {
  if (ctx.personalSessions.scan().sessions.has(id)) throw personalSessionError();
}

/** A route index: decimal digits only, at most 6, else null. */
function indexParam(text: string): number | null {
  if (text === '' || text.length > 6) return null;
  let n = 0;
  for (let i = 0; i < text.length; i++) {
    const digit = text.charCodeAt(i) - 48;
    if (digit < 0 || digit > 9) return null;
    n = n * 10 + digit;
  }
  return n;
}

/** `:call/:n`: the n-th picture (from 0) a tool call read, from any agent home: `{mediaType, data}` (base64). */
export function handleSessionPicture(ctx: WorkerApiContext, req: ApiRequest): SessionPictureResponse {
  const n = indexParam(req.params.n);
  if (n === null) throw ApiError.badRequest('n must be a picture index');
  const { id, call } = req.params;
  let read = ctx.agentSessions.picture(id, call, n);
  for (const reader of [ctx.chatSessions, ctx.personalSessions]) {
    if (!read.ok && read.error === 'no-session') read = reader.picture(id, call, n);
  }
  if (read.ok) return { mediaType: read.mediaType, data: read.data };
  switch (read.error) {
    case 'no-session':
      throw ApiError.notFound(`Session ${id} not found`);
    case 'not-found':
      throw ApiError.notFound('Picture not found');
    case 'unsupported':
      throw new ApiError('E_UNSUPPORTED_MEDIA_TYPE', 'This kind of picture is not served');
    case 'too-large':
      throw ApiError.payloadTooLarge('This picture is too large to show');
  }
}

/** One picture a prompt-pictures key names: a stored prompt's (`p<n>.<block>`) or a live message's. */
export type PictureKey = { key: string; block: number } & (
  | { kind: 'disk'; prompt: number }
  | { kind: 'live'; ref: string }
);

/** The pattern `routePatternFor` gives the prompt-pictures route. */
export const PROMPT_PICTURES_ROUTE = 'GET /api/sessions/:id/prompt-pictures';

function isLowerHex(code: number): boolean {
  return (code >= 0x30 && code <= 0x39) || (code >= 0x61 && code <= 0x66);
}

/** A lowercase UUID as `randomUUID` writes it: 8-4-4-4-12 hex digits. */
function isUuid(text: string): boolean {
  if (text.length !== 36) return false;
  for (let i = 0; i < text.length; i++) {
    const dash = i === 8 || i === 13 || i === 18 || i === 23;
    if (dash ? text.charCodeAt(i) !== 0x2d : !isLowerHex(text.charCodeAt(i))) return false;
  }
  return true;
}

/** `<ref>.<block>`, split at the last dot; null for anything else. */
function parsePictureKey(key: string): PictureKey | null {
  const dot = key.lastIndexOf('.');
  if (dot === -1) return null;
  const ref = key.slice(0, dot);
  const block = indexParam(key.slice(dot + 1));
  if (block === null) return null;
  if (ref.startsWith(LIVE_PICTURES_PREFIX)) {
    return isUuid(ref.slice(LIVE_PICTURES_PREFIX.length)) ? { key, block, kind: 'live', ref } : null;
  }
  if (!ref.startsWith('p')) return null;
  const prompt = indexParam(ref.slice(1));
  return prompt === null ? null : { key, block, kind: 'disk', prompt };
}

/** `keys`: 1 to {@link PROMPT_PICTURES_MAX} picture keys split at commas; else the sentence a 400 says. */
export function parsePictureKeys(text: string | null): PictureKey[] | string {
  if (text === null || text === '') return 'keys must name at least one picture';
  const parts = text.split(',');
  if (parts.length > PROMPT_PICTURES_MAX) return `keys must name at most ${PROMPT_PICTURES_MAX} pictures`;
  const keys: PictureKey[] = [];
  for (const part of parts) {
    const key = parsePictureKey(part);
    if (key === null) return `keys holds a bad picture key: ${part.slice(0, 64)}`;
    keys.push(key);
  }
  return keys;
}

function readKeys(query: URLSearchParams): PictureKey[] {
  const keys = parsePictureKeys(query.get('keys'));
  if (typeof keys === 'string') throw ApiError.badRequest(keys);
  return keys;
}

/**
 * `?keys=p3.0,p3.2,…`: pictures of the session's typed prompts, from any agent home, in one read. A live key is
 * `no-key` here: only the host holds those (see {@link answerPromptPictures}).
 */
export function handleSessionPromptPictures(ctx: WorkerApiContext, req: ApiRequest): SessionPromptPicturesResponse {
  const keys = readKeys(req.query);
  const id = req.params.id;
  const wanted = keys.flatMap((k) => (k.kind === 'disk' ? [{ prompt: k.prompt, block: k.block }] : []));
  let read = ctx.agentSessions.promptPictures(id, wanted);
  for (const reader of [ctx.chatSessions, ctx.personalSessions]) if (!read.ok) read = reader.promptPictures(id, wanted);
  if (!read.ok) throw ApiError.notFound(`Session ${id} not found`);
  const found = read.pictures;
  let next = 0;
  const pictures = keys.map((k): PromptPictureAnswer => {
    if (k.kind === 'live') return { key: k.key, error: 'no-key' };
    const picture = found[next++]!;
    return picture.ok
      ? { key: k.key, mediaType: picture.mediaType, data: picture.data }
      : { key: k.key, error: picture.error };
  });
  return { pictures };
}

/** A picture of a message the host sent in this app run: its bytes, the disk ref it moved to, or null when not held. */
export type LivePicture = { mediaType: string; data: string } | { disk: string } | null;

/**
 * The prompt-pictures route as the host answers it: live keys from `live`, the rest (and live pictures that moved to
 * disk) read on the worker by `disk` in one call, given the disk keys joined by commas. Answers in key order.
 */
export async function answerPromptPictures(
  query: URLSearchParams,
  live: (ref: string, block: number) => LivePicture,
  disk: (keys: string) => Promise<ApiResponse>,
): Promise<ApiResponse> {
  const keys = parsePictureKeys(query.get('keys'));
  if (typeof keys === 'string') return failure('E_BAD_REQUEST', keys);
  const answers: Array<PromptPictureAnswer | { key: string; ask: string }> = [];
  let held = false;
  for (const k of keys) {
    if (k.kind === 'disk') {
      answers.push({ key: k.key, ask: k.key });
      continue;
    }
    const picture = live(k.ref, k.block);
    if (picture !== null && 'disk' in picture) answers.push({ key: k.key, ask: pictureKey(picture.disk, k.block) });
    else {
      held = true;
      answers.push(picture === null ? { key: k.key, error: 'no-key' } : { key: k.key, ...picture });
    }
  }
  const asks = [...new Set(answers.flatMap((a) => ('ask' in a ? [a.ask] : [])))];
  let read = new Map<string, PromptPictureAnswer>();
  if (asks.length > 0) {
    const response = await disk(asks.join(','));
    if (!response.ok && !held) return response;
    if (response.ok) {
      const body = response.body as SessionPromptPicturesResponse;
      read = new Map(body.pictures.map((p) => [p.key, p]));
    }
  }
  const pictures = answers.map((a): PromptPictureAnswer => {
    if (!('ask' in a)) return a;
    return { ...(read.get(a.ask) ?? { error: 'not-found' }), key: a.key };
  });
  return { ok: true, status: 200, body: { pictures } satisfies SessionPromptPicturesResponse };
}

/** `?turn=<n>`: one turn as an agent timeline. Metadata only. */
export function handleSessionTimeline(ctx: WorkerApiContext, req: ApiRequest): unknown {
  const turn = queryInt(req.query, 'turn');
  if (turn === null || !Number.isSafeInteger(turn) || turn < 1) {
    throw ApiError.badRequest('turn must be a positive integer');
  }
  const timeline = ctx.agentSessions.timeline(req.params.id, turn) ?? ctx.chatSessions.timeline(req.params.id, turn);
  if (timeline === null) throw ApiError.notFound(`Session ${req.params.id} not found`);
  if (timeline === 'no-turn') throw ApiError.notFound(`Turn ${String(turn)} not found in session ${req.params.id}`);
  return timeline;
}

export function handleSessionRename(ctx: WorkerApiContext, req: ApiRequest): unknown {
  const id = req.params.id;
  return writing(() => {
    assertSessionIdShape(id);
    refusePersonalSession(ctx, id);
    // An unknown id is a 404 even when the body is also bad.
    if (!ctx.agentSessions.scan().sessions.has(id)) throw new SessionWriteError('not-found', `Session ${id} not found`);
    const body = requireBody(req);
    const raw = typeof body === 'object' && body !== null ? (body as { title?: unknown }).title : undefined;
    return renameSession(ctx.agentSessions, id, validateRenameTitle(raw));
  });
}

export function handleSessionDelete(ctx: WorkerApiContext, req: ApiRequest): unknown {
  return writing(() => {
    refusePersonalSession(ctx, req.params.id);
    return deleteSession(ctx.agentSessions, req.params.id);
  });
}
