/**
 * What a paired device may do with a host's engine and models (`/remote/manage/*`): the one list of calls, read by the
 * gateway, by the host's call into its own runtime and by the client before it sends, and the copy of each answer that
 * may leave the host. An answer is built field by field, so a field the runtime gains later stays on the host.
 */

import type {
  ApiCall,
  ApiResponse,
  ManagedCatalogBlocker,
  ManagedCatalogBuild,
  ManagedCatalogDraft,
  ManagedCatalogItem,
  ManagedCompanion,
  ManagedDownloadJob,
  ManagedHostInfo,
  ManagedModel,
  RemoteEngineOffReason,
  RemoteHostApiRequest,
  RemoteHostEngine,
} from '@mlx-node/dashboard';

import type { SupervisorState } from '../main/supervisor/types.js';

/** {@link RemoteHostEngine} of a host with nothing to serve from. */
export type HostEngineOff = Exclude<RemoteHostEngine, 'running'>;

export const MANAGE_PREFIX = '/remote/manage/';
export const MAX_MANAGE_BODY_BYTES = 4 * 1024;
export const MAX_MANAGE_RESPONSE_BYTES = 4 * 1024 * 1024;

const RUNTIME_CALL_MS = 10_000;
/** The runtime gives Hugging Face 15 s to answer. */
const CATALOG_UPDATES_CALL_MS = 18_000;
const TELEMETRY_CALL_MS = 5_000;

const MAX_SLUG_CHARS = 256;
const MAX_DOWNLOAD_ID_CHARS = 64;
const MAX_MESSAGE_CHARS = 500;
const MAX_REASON_CHARS = 64;

const DOWNLOAD_PREFIX = 'downloads/';

const ROUTE_METHODS: ReadonlyMap<string, readonly string[]> = new Map([
  ['host', ['GET']],
  ['models', ['GET']],
  ['catalog', ['GET']],
  ['catalog/updates', ['GET']],
  ['downloads', ['GET', 'POST']],
  ['engine/start', ['POST']],
  ['engine/stop', ['POST']],
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isLetterOrDigit(ch: string): boolean {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9');
}

/** Letters, digits and `-`, as the runtime's UUIDs: nothing a URL or a router could read in another way. */
function isDownloadId(value: string): boolean {
  if (value.length === 0 || value.length > MAX_DOWNLOAD_ID_CHARS) return false;
  for (const ch of value) {
    if (!isLetterOrDigit(ch) && ch !== '-') return false;
  }
  return true;
}

function isSlug(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= MAX_SLUG_CHARS;
}

/**
 * The folders the picture model files install to, as the catalog names them. A paired device manages the chat models
 * only: it starts none of these downloads and sees none of them in the list.
 */
export const PICTURE_PART_FOLDERS: ReadonlySet<string> = new Set([
  'qwen-image-2.1-gguf',
  'qwen3-vl-8b-instruct-gguf',
  'qwen-image-2.1',
  'qwen-image-2.1-pe-t2i-gguf-q8_0',
  'qwen-image-2.1-pe-i2i-gguf-q8_0',
  'qwen-image-2512-gguf',
  'qwen-image-2512-lightning',
  'qwen-image-edit-2511-gguf',
  'qwen-image-edit-2511-lightning',
  'qwen2.5-vl-7b-instruct-gguf',
  'qwen-image-2512',
]);

export type ManageRoute = 'allowed' | 'not-found' | 'method-not-allowed';

/**
 * Whether `method path` is on the list. `path` is the text after {@link MANAGE_PREFIX} as it came over the wire, never
 * decoded or normalized: a query, an escape, a dot segment or a trailing slash is another path, so it is not found.
 */
export function manageRoute(method: string, path: string): ManageRoute {
  const methods =
    ROUTE_METHODS.get(path) ??
    (path.startsWith(DOWNLOAD_PREFIX) && isDownloadId(path.slice(DOWNLOAD_PREFIX.length)) ? ['DELETE'] : null);
  if (methods === null) return 'not-found';
  return methods.includes(method) ? 'allowed' : 'method-not-allowed';
}

/** A body is for a download's start alone: exactly `{ slug }`. */
export function manageTakesBody(method: string, path: string): boolean {
  return method === 'POST' && path === 'downloads';
}

/** The call for `method path body`, or null when any part of it is not on the list. */
export function parseManageRequest(method: unknown, path: unknown, body: unknown): RemoteHostApiRequest | null {
  if (typeof method !== 'string' || typeof path !== 'string' || manageRoute(method, path) !== 'allowed') return null;
  if (manageTakesBody(method, path)) {
    if (!isRecord(body) || Object.keys(body).length !== 1 || !isSlug(body.slug)) return null;
    if (PICTURE_PART_FOLDERS.has(body.slug)) return null;
    return { method: 'POST', path: 'downloads', body: { slug: body.slug } };
  }
  if (body !== undefined) return null;
  // `manageRoute` let only the union's own method and path pairs through.
  return { method, path } as RemoteHostApiRequest;
}

export function isMutation(request: RemoteHostApiRequest): boolean {
  return request.method !== 'GET';
}

/** The runtime call of `request`. */
export function manageRuntimeCall(request: RemoteHostApiRequest): ApiCall {
  return {
    method: request.method,
    path: `/api/${request.path}`,
    ...('body' in request ? { body: { slug: request.body.slug } } : {}),
  };
}

/**
 * How long the gateway waits for the host's own runtime to answer `call`, or null for a call it must never make: only
 * {@link manageRuntimeCall} and the two telemetry reads are its to send.
 */
export function hostControlTimeoutMs(call: ApiCall): number | null {
  if (call.method === 'GET' && call.body === undefined) {
    if (call.path === '/api/runtime/live') return TELEMETRY_CALL_MS;
    if (call.path === '/api/chat/ui') return TELEMETRY_CALL_MS;
    if (call.path.startsWith('/api/runtime/series?')) {
      const url = URL.canParse(call.path, 'http://localhost') ? new URL(call.path, 'http://localhost') : null;
      return url?.origin === 'http://localhost' && url.pathname === '/api/runtime/series' ? TELEMETRY_CALL_MS : null;
    }
  }
  if (!call.path.startsWith('/api/')) return null;
  const request = parseManageRequest(call.method, call.path.slice('/api/'.length), call.body);
  if (request === null) return null;
  return request.path === 'catalog/updates' ? CATALOG_UPDATES_CALL_MS : RUNTIME_CALL_MS;
}

/** What came of a call to the host's runtime. `no-answer`: it was sent, so a change may have been made. */
export type HostControlOutcome =
  | { kind: 'answered'; response: ApiResponse }
  | { kind: 'not-sent' }
  | { kind: 'no-answer' };

/** The engine a paired device is told about, from the supervisor; a host without a target is never `running`. */
export function engineOffOf(state: SupervisorState): HostEngineOff {
  switch (state) {
    case 'failed':
      return 'failed';
    case 'stopped':
      return 'stopped';
    default:
      return 'starting';
  }
}

export function isHostEngineOff(value: unknown): value is HostEngineOff {
  return value === 'stopped' || value === 'starting' || value === 'failed' || value === 'remote-engine';
}

export function isRemoteHostEngine(value: unknown): value is RemoteHostEngine {
  return value === 'running' || isHostEngineOff(value);
}

/** A host that does not say why (Portato 0.0.32 and older) reads as stopped. */
export function engineOffReason(engine: unknown): RemoteEngineOffReason {
  switch (engine) {
    case 'starting':
      return 'engine-starting';
    case 'failed':
      return 'engine-failed';
    case 'remote-engine':
      return 'host-uses-remote-engine';
    default:
      return 'engine-stopped';
  }
}

export function engineOffMessage(reason: RemoteEngineOffReason, hostName: string): string {
  switch (reason) {
    case 'engine-stopped':
      return `The engine on ${hostName} is not running.`;
    case 'engine-starting':
      return `The engine on ${hostName} is starting. Try again in a moment.`;
    case 'engine-failed':
      return `The engine on ${hostName} could not start. Its Engine page shows the reason.`;
    case 'host-uses-remote-engine':
      return `${hostName} is using the engine of another device. Switch it back to its own engine first.`;
  }
}

// ---------------------------------------------------------------------------
// Answers that leave the host
// ---------------------------------------------------------------------------

/**
 * Whether `text` may hold a place on a disk: a `\`, a `~`, or a `/` that does not join two names (`org/repo`,
 * `gguf/model.gguf`). Errs on the side of yes.
 */
export function mayHoldPath(text: string): boolean {
  let before = '';
  for (const ch of text) {
    if (ch === '\\' || ch === '~') return true;
    if (ch === '/' && !(isLetterOrDigit(before) || before === '_' || before === '-' || before === '.')) return true;
    before = ch;
  }
  return false;
}

const MODELS_DIR_UNAVAILABLE = 'models-dir-unavailable';

export function isReason(value: unknown): value is string {
  if (typeof value !== 'string' || value.length === 0 || value.length > MAX_REASON_CHARS) return false;
  for (const ch of value) {
    if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch === '-')) return false;
  }
  return true;
}

export interface ManageFailure {
  status: number;
  code: string;
  message: string;
  reason?: string;
}

/** A refusal of the runtime as a paired device may read it. */
export function manageFailure(response: Extract<ApiResponse, { ok: false }>): ManageFailure {
  const reason = isReason(response.reason) ? response.reason : undefined;
  const message =
    reason === MODELS_DIR_UNAVAILABLE
      ? 'The models folder on the host is not available. Connect its disk, then try again.'
      : response.message.length === 0 || response.message.length > MAX_MESSAGE_CHARS || mayHoldPath(response.message)
        ? 'The host could not do this.'
        : response.message;
  return { status: response.status, code: response.code, message, ...(reason !== undefined ? { reason } : {}) };
}

function text(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

/** For text that a file or a folder on the host gives: a checkpoint's own label, a marker's repository. */
function diskText(value: unknown): string {
  return typeof value === 'string' && !mayHoldPath(value) ? value : '';
}

function diskTextOrNull(value: unknown): string | null {
  return diskText(value) || null;
}

/** One entry of the models folder. */
function folderName(value: unknown): string {
  return typeof value === 'string' && !value.includes('/') && !value.includes('\\') ? value : '';
}

function count(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0;
}

function countOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** `{ [key]: value }` for a field the local route sends only when it has it. */
function optional<K extends string, V>(key: K, value: V | undefined): { [P in K]?: V } {
  return value === undefined ? {} : ({ [key]: value } as { [P in K]?: V });
}

function optionalText(value: unknown): string | undefined {
  return typeof value === 'string' ? value : undefined;
}

function optionalCount(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function optionalFlag(value: unknown): boolean | undefined {
  return typeof value === 'boolean' ? value : undefined;
}

function rows<T>(value: unknown, row: (item: Record<string, unknown>) => T | null): T[] {
  if (!Array.isArray(value)) return [];
  const out: T[] = [];
  for (const item of value) {
    const copy = isRecord(item) ? row(item) : null;
    if (copy !== null) out.push(copy);
  }
  return out;
}

function diskTexts(value: unknown): string[] {
  return Array.isArray(value) ? value.map(diskText).filter((item) => item !== '') : [];
}

function locatedMode(value: unknown): 'shared' | 'linked' | null {
  return value === 'shared' || value === 'linked' ? value : null;
}

function managedModel(row: Record<string, unknown>): ManagedModel | null {
  const name = folderName(row.name);
  if (name === '') return null;
  const located = isRecord(row.located) ? row.located : null;
  const mode = locatedMode(located?.mode);
  return {
    name,
    modelType: diskText(row.modelType),
    quant: diskTextOrNull(row.quant),
    contextWindow: countOrNull(row.contextWindow),
    sizeBytes: count(row.sizeBytes),
    fileCount: count(row.fileCount),
    servedIds: diskTexts(row.servedIds),
    located:
      located === null || mode === null
        ? null
        : { mode, filesAvailable: located.filesAvailable === true, filesStay: located.filesStay === true },
    link: row.link === true,
  };
}

function managedCompanion(row: Record<string, unknown>): ManagedCompanion | null {
  const name = folderName(row.name);
  return name === '' ? null : { name, sizeBytes: count(row.sizeBytes), fileCount: count(row.fileCount) };
}

function entryKind(value: unknown): 'directory' | 'symlink' | 'file' | null {
  return value === 'directory' || value === 'symlink' || value === 'file' ? value : null;
}

function managedBlocker(value: unknown): ManagedCatalogBlocker | null {
  if (!isRecord(value)) return null;
  const kind = entryKind(value.kind);
  if (kind === null) return null;
  return {
    kind,
    fileCount: count(value.fileCount),
    sizeBytes: count(value.sizeBytes),
    truncated: value.truncated === true,
    listed: value.listed === true,
    modelLike: value.modelLike === true,
    holdsModel: value.holdsModel === true,
    dangling: value.dangling === true,
    linkToFile: value.linkToFile === true,
    locked: value.locked === true,
  };
}

function managedBuild(row: Record<string, unknown>): ManagedCatalogBuild | null {
  const slug = text(row.slug);
  if (slug === '') return null;
  const located = isRecord(row.located) ? row.located : null;
  const mode = locatedMode(located?.mode);
  return {
    id: text(row.id),
    hfRepo: text(row.hfRepo),
    sizeGb: count(row.sizeGb),
    source: text(row.source),
    ...optional('note', optionalText(row.note)),
    ...optional('included', optionalText(row.included)),
    ...optional('minMemoryGb', optionalCount(row.minMemoryGb)),
    ...optional('minGpuMemoryGb', optionalCount(row.minGpuMemoryGb)),
    ...optional('preferOnUnifiedCuda', optionalFlag(row.preferOnUnifiedCuda)),
    ...optional('unifiedCudaOnly', optionalFlag(row.unifiedCudaOnly)),
    ...optional('preferFromMemoryGb', optionalCount(row.preferFromMemoryGb)),
    ...optional('assetsRepo', optionalText(row.assetsRepo)),
    slug,
    installed: row.installed === true,
    present: row.present === true,
    heldBy: typeof row.heldBy === 'string' ? diskText(row.heldBy) || 'another model' : null,
    blockedByForeignDir: row.blockedByForeignDir === true,
    blocker: managedBlocker(row.blocker),
    localRevision: diskTextOrNull(row.localRevision),
    localAssetsRepo: diskTextOrNull(row.localAssetsRepo),
    localAssetsRevision: diskTextOrNull(row.localAssetsRevision),
    ...optional('lacksNamedFile', row.lacksNamedFile === true ? (true as const) : undefined),
    located: located === null || mode === null ? null : { mode, filesAvailable: located.filesAvailable === true },
    listed: row.listed === true,
  };
}

function managedDraft(value: unknown): ManagedCatalogDraft | null {
  if (!isRecord(value) || text(value.slug) === '') return null;
  return {
    label: text(value.label),
    hfRepo: text(value.hfRepo),
    sizeGb: count(value.sizeGb),
    ...optional('autoInstall', optionalFlag(value.autoInstall)),
    slug: text(value.slug),
    installed: value.installed === true,
    present: value.present === true,
    blockedByForeignDir: value.blockedByForeignDir === true,
    blocker: managedBlocker(value.blocker),
    localRevision: diskTextOrNull(value.localRevision),
  };
}

function managedCatalogItem(row: Record<string, unknown>): ManagedCatalogItem | null {
  const builds = rows(row.builds, managedBuild);
  if (builds.length === 0) return null;
  const draft = managedDraft(row.draft);
  const platforms = Array.isArray(row.platforms)
    ? (row.platforms.filter((item) => typeof item === 'string') as NodeJS.Platform[])
    : undefined;
  return {
    label: text(row.label),
    description: text(row.description),
    category: row.category === 'systemone' ? 'systemone' : 'chat',
    ...optional('minMemoryGb', optionalCount(row.minMemoryGb)),
    ...optional('isDefault', optionalFlag(row.isDefault)),
    ...optional('hidden', optionalFlag(row.hidden)),
    ...optional('platforms', platforms),
    builds,
    ...optional('draft', draft ?? undefined),
  };
}

const JOB_KINDS: readonly ManagedDownloadJob['kind'][] = ['install', 'update', 'cleanup', 'locate'];
const REMOVED: readonly NonNullable<ManagedDownloadJob['removed']>[] = ['link', 'trash'];
const JOB_STATES: readonly ManagedDownloadJob['state'][] = ['running', 'committing', 'done', 'error', 'cancelled'];

function managedJob(row: Record<string, unknown>): ManagedDownloadJob | null {
  const id = text(row.id);
  const kind = JOB_KINDS.find((item) => item === row.kind);
  const state = JOB_STATES.find((item) => item === row.state);
  if (!isDownloadId(id) || kind === undefined || state === undefined) return null;
  if (typeof row.slug === 'string' && PICTURE_PART_FOLDERS.has(row.slug)) return null;
  const entry = isRecord(row.entry) ? row.entry : null;
  const replaced = entryKind(entry?.kind);
  return {
    id,
    slug: folderName(row.slug),
    repo: diskText(row.repo),
    kind,
    state,
    receivedBytes: count(row.receivedBytes),
    totalBytes: count(row.totalBytes),
    ...optional(
      'removed',
      REMOVED.find((item) => item === row.removed),
    ),
    ...optional('entry', replaced === null ? undefined : { kind: replaced, linkToFile: entry?.linkToFile === true }),
  };
}

function managedHost(body: Record<string, unknown>): ManagedHostInfo | null {
  if (typeof body.totalMemBytes !== 'number' || typeof body.platform !== 'string') return null;
  const gpu = isRecord(body.gpu) ? body.gpu : null;
  return {
    totalMemBytes: count(body.totalMemBytes),
    diskFreeBytes: countOrNull(body.diskFreeBytes),
    platform: diskText(body.platform) as NodeJS.Platform,
    ...optional(
      'gpu',
      gpu === null
        ? undefined
        : {
            backend: diskText(gpu.backend),
            totalMemoryBytes: count(gpu.totalMemoryBytes),
            ...optional('isUnifiedMemory', optionalFlag(gpu.isUnifiedMemory)),
          },
    ),
    engineControl: body.engineControl === true,
    ...optional('engine', isRemoteHostEngine(body.engine) ? body.engine : undefined),
  };
}

/**
 * The answer to `request` without anything that names a place on the host's disk, or null when `body` is not such an
 * answer. The host applies it before it sends, and the client to what it gets, so a page never meets another shape.
 */
export function projectManageReply(request: RemoteHostApiRequest, body: unknown): object | null {
  if (!isRecord(body)) return null;
  if (request.method === 'GET') {
    switch (request.path) {
      case 'host':
        return managedHost(body);
      case 'models':
        if (!Array.isArray(body.models)) return null;
        return {
          models: rows(body.models, managedModel),
          companions: rows(body.companions, managedCompanion),
          warnings: diskTexts(body.warnings),
        };
      case 'catalog':
        return Array.isArray(body.items) ? { items: rows(body.items, managedCatalogItem) } : null;
      case 'catalog/updates':
        if (!Array.isArray(body.items)) return null;
        return {
          items: rows(body.items, (row) => {
            const hfRepo = diskText(row.hfRepo);
            const remoteRevision = diskText(row.remoteRevision);
            return hfRepo === '' || remoteRevision === '' ? null : { hfRepo, remoteRevision };
          }),
        };
      case 'downloads':
        return Array.isArray(body.jobs) ? { jobs: rows(body.jobs, managedJob) } : null;
    }
  }
  if (request.method === 'DELETE') {
    return body.cancelled === true ? { cancelled: true, id: request.path.slice(DOWNLOAD_PREFIX.length) } : null;
  }
  if (request.path === 'downloads') {
    const id = text(body.id);
    const kind = JOB_KINDS.find((item) => item === body.kind);
    if (!isDownloadId(id) || kind === undefined) return null;
    return { id, slug: request.body.slug, repo: diskText(body.repo), kind };
  }
  const action = request.path === 'engine/start' ? 'start' : 'stop';
  return body.requested === action ? { requested: action } : null;
}
