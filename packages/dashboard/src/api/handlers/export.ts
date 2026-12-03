/**
 * Export for debug. The two session routes run on the database worker, which reads the session files and writes the
 * zip with synchronous fs; the transport thread puts in what only it holds (the app's secrets, this computer's names,
 * the setup) before the call goes there (`runtime.ts`). Show in Finder is a message to MAIN.
 */

import { isAbsolute } from 'node:path';

import { assertSessionIdShape, SessionWriteError } from '../../agent-sessions/writes.js';
import { workIds } from '../../chat/index-file.js';
import { SnapshotTooLargeError } from '../../export/collect.js';
import { AGENT_KINDS } from '../../export/detect.js';
import {
  personalScan,
  saveExport,
  scanSnapshot,
  takeSnapshot,
  type ExportHostInput,
  type SetupFacts,
} from '../../export/export.js';
import {
  EXPORT_GROUPS,
  EXTRA_MAX,
  EXTRA_TEXT_MAX,
  FINDINGS_SHOWN_MAX,
  isExportGroup,
  type ExportExtra,
  type ExportSaveBody,
  type ExportScanResponse,
  type ExportSaveResponse,
} from '../../export/types.js';
import { ZipTooLargeError } from '../../export/zip.js';
import { requireBody, type ApiRequest, type MainApiContext, type WorkerApiContext } from '../context.js';
import { ApiError } from '../errors.js';

/** The patterns `routePatternFor` gives the two session routes. */
export const EXPORT_SCAN_ROUTE = 'POST /api/sessions/:id/export/scan';
export const EXPORT_SAVE_ROUTE = 'POST /api/sessions/:id/export';
export const NO_REVEAL = 'no-reveal';
export const EXPORT_EXPIRED = 'export-expired';
export const EXPORT_TOO_LARGE = 'export-too-large';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function exactKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && own.every((key) => keys.includes(key));
}

function stringList(value: unknown, max: number, each: (item: string) => boolean): string[] | null {
  if (!Array.isArray(value) || value.length > max) return null;
  for (const item of value) if (typeof item !== 'string' || !each(item)) return null;
  return value as string[];
}

function isFindingId(text: string): boolean {
  if (text.length < 2 || text.length > 8 || text[0] !== 'f') return false;
  for (let i = 1; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code < 48 || code > 57) return false;
  }
  return true;
}

function isSnapshotId(text: string): boolean {
  if (text.length !== 36) return false;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    const dash = i === 8 || i === 13 || i === 18 || i === 23;
    if (dash ? code !== 45 : !((code >= 48 && code <= 57) || (code >= 97 && code <= 102))) return false;
  }
  return true;
}

function readExtra(value: unknown): ExportExtra | null {
  if (!isRecord(value) || !exactKeys(value, ['text', 'kind'])) return null;
  const { text, kind } = value;
  if (typeof text !== 'string' || text.length < 2 || text.length > EXTRA_TEXT_MAX) return null;
  if (typeof kind !== 'string' || !(AGENT_KINDS as readonly string[]).includes(kind)) return null;
  return { text, kind: kind as ExportExtra['kind'] };
}

/** `{snapshot, contents, keep, extra}` exactly, or the sentence a 400 says. */
export function readExportSaveBody(body: unknown): ExportSaveBody | string {
  const shape = 'Expected {"snapshot", "contents", "keep", "extra"}.';
  if (!isRecord(body) || !exactKeys(body, ['snapshot', 'contents', 'keep', 'extra'])) return shape;
  if (typeof body.snapshot !== 'string' || !isSnapshotId(body.snapshot)) return 'snapshot must be a scan id.';
  const contents = stringList(body.contents, EXPORT_GROUPS.length, isExportGroup);
  if (contents === null || contents.length === 0 || new Set(contents).size !== contents.length) {
    return 'contents must name at least one content, each once.';
  }
  const keep = stringList(body.keep, FINDINGS_SHOWN_MAX, isFindingId);
  if (keep === null) return 'keep must list finding ids.';
  if (!Array.isArray(body.extra) || body.extra.length > EXTRA_MAX) return `extra must list at most ${EXTRA_MAX} rows.`;
  const extra: ExportExtra[] = [];
  for (const item of body.extra) {
    const row = readExtra(item);
    if (row === null) return 'extra rows must be {"text", "kind"}.';
    extra.push(row);
  }
  return { snapshot: body.snapshot, contents: contents as ExportSaveBody['contents'], keep, extra };
}

function sessionIdParam(id: string): string {
  try {
    assertSessionIdShape(id);
  } catch (err) {
    if (err instanceof SessionWriteError) throw ApiError.badRequest(err.message);
    throw err;
  }
  return id;
}

function stringOrNull(value: unknown): value is string | null {
  return value === null || typeof value === 'string';
}

function readSetup(value: unknown): SetupFacts | null {
  if (!isRecord(value)) return null;
  const { portato, platform, release, arch, chip, memoryBytes, agent, models } = value;
  if (typeof portato !== 'string' || typeof platform !== 'string' || typeof release !== 'string') return null;
  if (typeof arch !== 'string' || !stringOrNull(chip) || !stringOrNull(agent)) return null;
  if (memoryBytes !== null && typeof memoryBytes !== 'number') return null;
  if (!Array.isArray(models)) return null;
  return value as unknown as SetupFacts;
}

/** The transport thread's part of a scan call; a page never sends one (`runtime.ts` replaces the body). */
function readHostInput(body: unknown): ExportHostInput | null {
  if (!isRecord(body) || !exactKeys(body, ['host']) || !isRecord(body.host)) return null;
  const { needles, names, setup } = body.host;
  if (!Array.isArray(needles) || !needles.every((n) => typeof n === 'string')) return null;
  if (!isRecord(names) || typeof names.home !== 'string' || !stringOrNull(names.user) || !stringOrNull(names.host)) {
    return null;
  }
  const facts = readSetup(setup);
  if (facts === null) return null;
  return {
    needles: needles as string[],
    names: { home: names.home, user: names.user as string | null, host: names.host as string | null },
    setup: facts,
  };
}

/** `POST /api/sessions/:id/export/scan`: the snapshot and its findings. The agent's state is added by the host. */
export function handleExportScan(ctx: WorkerApiContext, req: ApiRequest): Omit<ExportScanResponse, 'agent'> {
  const id = sessionIdParam(req.params.id);
  const host = readHostInput(requireBody(req));
  if (host === null) throw ApiError.badRequest('This request takes no body.');
  const store = ctx.exportSnapshots;
  if (store === undefined) throw ApiError.unavailable('Export for debug is not available.');
  let snapshot;
  try {
    snapshot = takeSnapshot(
      {
        agentSessions: ctx.agentSessions,
        chatSessions: ctx.chatSessions,
        dash: ctx.dash,
        workIds: workIds(ctx.chatIndex()),
      },
      id,
      host,
    );
  } catch (err) {
    if (err instanceof SnapshotTooLargeError) throw new ApiError('E_PAYLOAD_TOO_LARGE', err.message, EXPORT_TOO_LARGE);
    // An fs error's own message names a path.
    throw ApiError.internal('The session could not be read.');
  }
  if (snapshot === null) throw ApiError.notFound(`Session ${id} not found`);
  const scan = scanSnapshot(snapshot, personalScan(ctx.modelsDir));
  store.put(snapshot);
  return scan;
}

/** `POST /api/sessions/:id/export`: the zip of the snapshot with the user's choices, in the save folder. */
export function handleExportSave(ctx: WorkerApiContext, req: ApiRequest): Omit<ExportSaveResponse, 'canReveal'> {
  const id = sessionIdParam(req.params.id);
  const body = readExportSaveBody(requireBody(req));
  if (typeof body === 'string') throw ApiError.badRequest(body);
  const store = ctx.exportSnapshots;
  if (store === undefined || ctx.exportDir === undefined) {
    throw ApiError.unavailable('Export for debug is not available.');
  }
  const snapshot = store.get(body.snapshot);
  if (snapshot === null || snapshot.sessionId !== id) {
    throw ApiError.conflict('This export is too old. Open it again.', EXPORT_EXPIRED);
  }
  try {
    return saveExport(snapshot, body, ctx.exportDir, Date.now());
  } catch (err) {
    if (err instanceof ZipTooLargeError) {
      throw new ApiError('E_PAYLOAD_TOO_LARGE', 'The zip is over 50 MB. Leave out some contents.', EXPORT_TOO_LARGE);
    }
    throw ApiError.internal('The zip could not be saved.');
  }
}

/** A saved export's path as the page sends it back: absolute, a `portato-debug-*.zip` name. */
export function readRevealBody(body: unknown): string | null {
  if (!isRecord(body) || !exactKeys(body, ['path']) || typeof body.path !== 'string') return null;
  const path = body.path;
  if (path.length > 4096 || !isAbsolute(path) || path.includes('\u0000')) return null;
  const slash = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'));
  const name = path.slice(slash + 1);
  return name.startsWith('portato-debug-') && name.endsWith('.zip') ? path : null;
}

/** `POST /api/app/reveal {path}`: MAIN shows the saved zip in Finder. 503 outside the app. */
export function handleReveal(ctx: Pick<MainApiContext, 'revealControl'>, req: ApiRequest): { requested: true } {
  const path = readRevealBody(requireBody(req));
  if (path === null) throw ApiError.badRequest('Expected {"path"} of a saved export.');
  if (ctx.revealControl === undefined) {
    throw new ApiError('E_UNAVAILABLE', 'Only the Portato app can show files in Finder.', NO_REVEAL);
  }
  ctx.revealControl(path);
  return { requested: true };
}
