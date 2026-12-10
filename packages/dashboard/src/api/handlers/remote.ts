/**
 * Remote Access routes (`/api/remote/*`), owned by the transport thread.
 *
 * State reads fall back to the local feed (or unavailable default) outside the desktop app, while mutating actions
 * validate their payloads strictly and forward to MAIN's `remoteControl` handler. `GET /api/remote/fs` browses
 * host directories directly with async fs.
 */

import { noBody } from '../../chat/route-input.js';
import { defaultUnavailableRemoteState } from '../../remote/feed.js';
import { listRemoteDirectory } from '../../remote/fs.js';
import {
  isActiveConnectionMode,
  isHostSharingMode,
  isRemoteScope,
  type AddManualServerRequest,
  type ConnectRemoteRequest,
  type PairHostRequest,
  type RemoteActionRequest,
  type RemoteFsListResponse,
  type RemoteHostApiRequest,
  type RemoteScope,
  type RequestPairRequest,
  type StartPairingRequest,
  type UpdateHostConfigRequest,
} from '../../remote/types.js';
import type { ApiCall } from '../../runtime.js';
import { requireBody, type ApiRequest, type MainApiContext } from '../context.js';
import { ApiError, failure, toFailure, type ApiResponse } from '../errors.js';

export const NO_REMOTE_CONTROL = 'no-remote-control';

export type RemoteControlHandler = (request: RemoteActionRequest) => Promise<ApiResponse>;

export type RemoteApiContext = Pick<MainApiContext, 'remoteFeed' | 'remoteControl'>;

const MAX_HOST_NAME_CHARS = 64;
const MAX_MANUAL_NAME_CHARS = 128;
const MAX_ID_CHARS = 256;
const PIN_PATTERN = /^\d{6}$/;
const SHORT_CODE_PATTERN = /^[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}$/;
const MISSING_VERIFICATION_CODE_MESSAGE =
  'Verification code (XXXX-XXXX) shown on the other device is required to pair safely.';

function normalizeShortCode(raw: string): string | null {
  const trimmed = raw.trim().toUpperCase();
  if (!SHORT_CODE_PATTERN.test(trimmed)) return null;
  const hex = trimmed.replace('-', '');
  return `${hex.slice(0, 4)}-${hex.slice(4, 8)}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function assertObjectBody(body: unknown, allowedKeys: readonly string[]): Record<string, unknown> {
  if (!isRecord(body)) throw ApiError.badRequest('Expected an object body.');
  for (const key of Object.keys(body)) {
    if (!allowedKeys.includes(key)) {
      throw ApiError.badRequest(`Unknown field "${key}".`);
    }
  }
  return body;
}

function isValidPort(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 1 && value <= 65535;
}

function requireIdParam(value: string | undefined, label: string): string {
  if (typeof value !== 'string' || value.includes('\0')) {
    throw ApiError.badRequest(`Expected a valid ${label}.`);
  }
  const trimmed = value.trim();
  if (trimmed.length === 0 || trimmed.length > MAX_ID_CHARS) {
    throw ApiError.badRequest(`Expected a valid ${label}.`);
  }
  return trimmed;
}

function requireRemoteControl(ctx: RemoteApiContext): RemoteControlHandler {
  if (ctx.remoteControl === undefined) {
    throw new ApiError(
      'E_UNAVAILABLE',
      'Remote access is only available in the Portato desktop app.',
      NO_REMOTE_CONTROL,
    );
  }
  return ctx.remoteControl;
}

function unwrapRemoteResult(res: ApiResponse): unknown {
  if (res.ok) return res.body;
  throw new ApiError(res.code, res.message, res.reason);
}

function readUpdateHostBody(body: unknown): UpdateHostConfigRequest {
  const record = assertObjectBody(body, ['mode', 'port', 'hostName', 'advertiseMdns']);
  const payload: UpdateHostConfigRequest = {};

  if (record.mode !== undefined) {
    if (!isHostSharingMode(record.mode)) {
      throw ApiError.badRequest('Field "mode" must be "off", "inference", or "control".');
    }
    payload.mode = record.mode;
  }

  if (record.port !== undefined) {
    if (!isValidPort(record.port)) {
      throw ApiError.badRequest('Field "port" must be an integer between 1 and 65535.');
    }
    payload.port = record.port;
  }

  if (record.hostName !== undefined) {
    if (typeof record.hostName !== 'string') {
      throw ApiError.badRequest('Field "hostName" must be a string.');
    }
    const trimmed = record.hostName.trim();
    if (trimmed.length === 0 || trimmed.length > MAX_HOST_NAME_CHARS) {
      throw ApiError.badRequest(`Field "hostName" must be 1 to ${MAX_HOST_NAME_CHARS} characters.`);
    }
    payload.hostName = trimmed;
  }

  if (record.advertiseMdns !== undefined) {
    if (typeof record.advertiseMdns !== 'boolean') {
      throw ApiError.badRequest('Field "advertiseMdns" must be a boolean.');
    }
    payload.advertiseMdns = record.advertiseMdns;
  }

  return payload;
}

function readStartPairingBody(body: unknown): StartPairingRequest {
  const record = assertObjectBody(body, ['scope']);
  if (!isRemoteScope(record.scope)) {
    throw ApiError.badRequest('Field "scope" must be "inference" or "control".');
  }
  return { scope: record.scope };
}

function readApprovePairRequestBody(body: unknown): RemoteScope {
  const record = assertObjectBody(body, ['scope']);
  if (!isRemoteScope(record.scope)) {
    throw ApiError.badRequest('Field "scope" must be "inference" or "control".');
  }
  return record.scope;
}

function readOutgoingPairId(record: Record<string, unknown>): string {
  if (typeof record.id !== 'string' || record.id.length === 0 || record.id.length > MAX_ID_CHARS) {
    throw ApiError.badRequest('Field "id" must be a non-empty string.');
  }
  return record.id;
}

function readRequestPairBody(body: unknown): RequestPairRequest {
  const record = assertObjectBody(body, ['id', 'hostId', 'host', 'port']);
  const payload: RequestPairRequest = { id: readOutgoingPairId(record) };

  if (record.hostId !== undefined) {
    if (typeof record.hostId !== 'string') {
      throw ApiError.badRequest('Field "hostId" must be a string.');
    }
    const trimmed = record.hostId.trim();
    if (trimmed.length === 0 || trimmed.length > MAX_ID_CHARS) {
      throw ApiError.badRequest('Field "hostId" must be a non-empty string.');
    }
    payload.hostId = trimmed;
  }

  if (record.host !== undefined) {
    if (typeof record.host !== 'string' || record.host.trim().length === 0) {
      throw ApiError.badRequest('Field "host" must be a non-empty string.');
    }
    payload.host = record.host.trim();
  }

  if (record.port !== undefined) {
    if (!isValidPort(record.port)) {
      throw ApiError.badRequest('Field "port" must be an integer between 1 and 65535.');
    }
    payload.port = record.port;
  }

  if ((payload.hostId === undefined) === (payload.host === undefined)) {
    throw ApiError.badRequest('Expected exactly one of "hostId" or "host".');
  }
  if (payload.hostId !== undefined && payload.port !== undefined) {
    throw ApiError.badRequest('Field "port" goes with "host", not "hostId".');
  }
  return payload;
}

function readPairHostBody(body: unknown): PairHostRequest {
  const record = assertObjectBody(body, ['host', 'port', 'pin', 'pairingCode', 'scope', 'expectedShortCode']);
  const payload: PairHostRequest = {};

  if (record.pairingCode !== undefined) {
    if (typeof record.pairingCode !== 'string' || record.pairingCode.trim().length === 0) {
      throw ApiError.badRequest('Field "pairingCode" must be a non-empty string.');
    }
    payload.pairingCode = record.pairingCode.trim();
  }

  if (record.host !== undefined) {
    if (typeof record.host !== 'string' || record.host.trim().length === 0) {
      throw ApiError.badRequest('Field "host" must be a non-empty string.');
    }
    payload.host = record.host.trim();
  }

  if (record.pin !== undefined) {
    if (typeof record.pin !== 'string' || !PIN_PATTERN.test(record.pin.trim())) {
      throw ApiError.badRequest('Field "pin" must be a 6-digit code.');
    }
    payload.pin = record.pin.trim();
  }

  if (record.port !== undefined) {
    if (!isValidPort(record.port)) {
      throw ApiError.badRequest('Field "port" must be an integer between 1 and 65535.');
    }
    payload.port = record.port;
  }

  if (record.scope !== undefined) {
    if (!isRemoteScope(record.scope)) {
      throw ApiError.badRequest('Field "scope" must be "inference" or "control".');
    }
    payload.scope = record.scope;
  }

  if (record.expectedShortCode !== undefined) {
    if (typeof record.expectedShortCode !== 'string') {
      throw ApiError.badRequest('Field "expectedShortCode" must be a string.');
    }
    const normalized = normalizeShortCode(record.expectedShortCode);
    if (normalized === null) {
      throw ApiError.badRequest(MISSING_VERIFICATION_CODE_MESSAGE);
    }
    payload.expectedShortCode = normalized;
  }

  // Without "host" the PIN goes to the Mac that approved this Mac's pair request.
  const hasCode = payload.pairingCode !== undefined;
  if (!hasCode && payload.pin === undefined) {
    throw ApiError.badRequest('Expected either "pairingCode" or a 6-digit "pin".');
  }
  if (!hasCode && payload.expectedShortCode === undefined) {
    throw ApiError.badRequest(MISSING_VERIFICATION_CODE_MESSAGE);
  }

  return payload;
}

function readAddManualHostBody(body: unknown): AddManualServerRequest {
  const record = assertObjectBody(body, ['name', 'url', 'token']);

  if (typeof record.name !== 'string') {
    throw ApiError.badRequest('Field "name" must be a string.');
  }
  const name = record.name.trim();
  if (name.length === 0 || name.length > MAX_MANUAL_NAME_CHARS) {
    throw ApiError.badRequest(`Field "name" must be 1 to ${MAX_MANUAL_NAME_CHARS} characters.`);
  }

  if (typeof record.url !== 'string') {
    throw ApiError.badRequest('Field "url" must be a string.');
  }
  const urlStr = record.url.trim();
  let parsed: URL;
  try {
    parsed = new URL(urlStr);
  } catch {
    throw ApiError.badRequest('Field "url" must be a valid http or https URL.');
  }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.hostname.length === 0) {
    throw ApiError.badRequest('Field "url" must use http: or https: with a valid host.');
  }

  const payload: AddManualServerRequest = { name, url: urlStr };
  if (record.token !== undefined) {
    if (typeof record.token !== 'string') {
      throw ApiError.badRequest('Field "token" must be a string.');
    }
    payload.token = record.token;
  }

  return payload;
}

function readConnectBody(body: unknown): ConnectRemoteRequest {
  const record = assertObjectBody(body, ['mode', 'hostId', 'startEngine']);
  if (!isActiveConnectionMode(record.mode)) {
    throw ApiError.badRequest('Field "mode" must be "local", "remote-engine", or "remote-control".');
  }

  const payload: ConnectRemoteRequest = { mode: record.mode };
  if (record.mode !== 'local') {
    if (typeof record.hostId !== 'string' || record.hostId.trim().length === 0) {
      throw ApiError.badRequest('Field "hostId" is required when connecting to a remote host.');
    }
    payload.hostId = record.hostId.trim();
  } else if (record.hostId !== undefined) {
    if (typeof record.hostId !== 'string') {
      throw ApiError.badRequest('Field "hostId" must be a string.');
    }
    const trimmed = record.hostId.trim();
    if (trimmed.length > 0) payload.hostId = trimmed;
  }

  if (record.startEngine !== undefined) {
    if (record.startEngine !== true || record.mode !== 'remote-engine') {
      throw ApiError.badRequest('Field "startEngine" must be true, with mode "remote-engine".');
    }
    payload.startEngine = true;
  }

  return payload;
}

/** `GET /api/remote/state` */
export async function handleRemoteState(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  if (ctx.remoteControl === undefined) {
    return ctx.remoteFeed?.current() ?? defaultUnavailableRemoteState();
  }
  return unwrapRemoteResult(await ctx.remoteControl({ action: 'get-state' }));
}

/** `PUT /api/remote/host` */
export async function handleRemoteHostUpdate(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const payload = readUpdateHostBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'update-host', payload }));
}

/** `POST /api/remote/host/pair/start` */
export async function handleRemotePairStart(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const payload = readStartPairingBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'start-pairing', payload }));
}

/** `POST /api/remote/host/pair/cancel` */
export async function handleRemotePairCancel(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cancel-pairing' }));
}

/** `POST /api/remote/host/pair/requests/:id/approve` */
export async function handleRemotePairRequestApprove(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const id = requireIdParam(req.params.id, 'pair request id');
  const scope = readApprovePairRequestBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'approve-pair-request', id, scope }));
}

/** `POST /api/remote/host/pair/requests/:id/deny` */
export async function handleRemotePairRequestDeny(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const id = requireIdParam(req.params.id, 'pair request id');
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'deny-pair-request', id }));
}

/** `DELETE /api/remote/host/devices/:id` */
export async function handleRemoteRevokeDevice(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const deviceId = requireIdParam(req.params.id, 'device id');
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'revoke-device', deviceId }));
}

/** `POST /api/remote/discover` */
export async function handleRemoteDiscover(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'discover' }));
}

/** `POST /api/remote/pair` */
export async function handleRemotePairHost(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const payload = readPairHostBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'pair-host', payload }));
}

/** `POST /api/remote/pair/request` */
export async function handleRemoteRequestPair(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const payload = readRequestPairBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'request-pair', payload }));
}

/** `POST /api/remote/pair/request/cancel` */
export async function handleRemoteCancelPairRequest(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const id = readOutgoingPairId(assertObjectBody(requireBody(req), ['id']));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cancel-pair-request', id }));
}

/** `POST /api/remote/pair/request/clear` */
export async function handleRemoteClearPairRequest(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const id = readOutgoingPairId(assertObjectBody(requireBody(req), ['id']));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'clear-pair-request', id }));
}

/** `POST /api/remote/hosts/manual` */
export async function handleRemoteAddManualHost(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const payload = readAddManualHostBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'add-manual-host', payload }));
}

/** `DELETE /api/remote/hosts/:id` */
export async function handleRemoteForgetHost(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const hostId = requireIdParam(req.params.id, 'host id');
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'forget-host', hostId }));
}

/** `POST /api/remote/connect` */
export async function handleRemoteConnect(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const payload = readConnectBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'connect', payload }));
}

type RemoteHandler = (ctx: RemoteApiContext, req: ApiRequest) => Promise<unknown>;

/** A route about the engine or the models of a paired Portato host: MAIN sends it there, connected or not. */
function hostApi(read: (req: ApiRequest) => RemoteHostApiRequest): RemoteHandler {
  return async (ctx, req) => {
    const hostId = requireIdParam(req.params.hostId, 'host id');
    const request = read(req);
    return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'host-api', hostId, ...request }));
  };
}

function bodilessHostApi(request: Exclude<RemoteHostApiRequest, { body: unknown }>): RemoteHandler {
  return hostApi((req) => {
    noBody(requireBody(req));
    return request;
  });
}

export const handleManagedHost = bodilessHostApi({ method: 'GET', path: 'host' });
export const handleManagedModels = bodilessHostApi({ method: 'GET', path: 'models' });
export const handleManagedCatalog = bodilessHostApi({ method: 'GET', path: 'catalog' });
export const handleManagedCatalogUpdates = bodilessHostApi({ method: 'GET', path: 'catalog/updates' });
export const handleManagedDownloads = bodilessHostApi({ method: 'GET', path: 'downloads' });
export const handleManagedEngineStart = bodilessHostApi({ method: 'POST', path: 'engine/start' });
export const handleManagedEngineStop = bodilessHostApi({ method: 'POST', path: 'engine/stop' });

/** `POST /api/remote/hosts/:hostId/downloads` with exactly `{ slug }`: an install, never a cleanup, Update or Locate. */
export const handleManagedDownloadStart = hostApi((req) => {
  const record = assertObjectBody(requireBody(req), ['slug']);
  if (typeof record.slug !== 'string' || record.slug.length === 0 || record.slug.length > MAX_ID_CHARS) {
    throw ApiError.badRequest('Field "slug" must be a non-empty string.');
  }
  return { method: 'POST', path: 'downloads', body: { slug: record.slug } };
});

export const handleManagedDownloadCancel = hostApi((req) => {
  noBody(requireBody(req));
  return { method: 'DELETE', path: `downloads/${requireIdParam(req.params.id, 'download id')}` };
});

const MAX_CLOUDFLARE_TOKEN_CHARS = 512;

function readCloudflareTokenBody(body: unknown): string {
  const record = assertObjectBody(body, ['token']);
  if (typeof record.token !== 'string') throw ApiError.badRequest('Field "token" must be a string.');
  const token = record.token.trim();
  let printable = token.length > 0 && token.length <= MAX_CLOUDFLARE_TOKEN_CHARS;
  for (let i = 0; printable && i < token.length; i++) {
    const code = token.charCodeAt(i);
    printable = code > 0x20 && code < 0x7f;
  }
  if (!printable) throw ApiError.badRequest('Paste the whole Cloudflare API token.');
  return token;
}

/** `POST /api/remote/host/cloudflare/set-up`: sign in to Cloudflare in the browser, then deploy the relay. */
export async function handleRemoteCloudflareSetUp(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cloudflare-set-up' }));
}

/** `POST /api/remote/host/cloudflare/token` */
export async function handleRemoteCloudflareToken(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const token = readCloudflareTokenBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cloudflare-set-up-token', token }));
}

/** `POST /api/remote/host/cloudflare/sign-in` */
export async function handleRemoteCloudflareSignIn(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cloudflare-sign-in' }));
}

/** `POST /api/remote/host/cloudflare/retry` */
export async function handleRemoteCloudflareRetry(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cloudflare-retry' }));
}

function readCloudflareAccountIdBody(body: unknown): string {
  const record = assertObjectBody(body, ['accountId']);
  const accountId = record.accountId;
  if (typeof accountId !== 'string' || accountId.length === 0 || accountId.length > MAX_ID_CHARS) {
    throw ApiError.badRequest('Field "accountId" must be a non-empty string.');
  }
  return accountId;
}

/** `POST /api/remote/host/cloudflare/pick-account`: the account a first setup deploys into, from `accounts`. */
export async function handleRemoteCloudflarePickAccount(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  const accountId = readCloudflareAccountIdBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cloudflare-pick-account', accountId }));
}

/** `POST /api/remote/host/cloudflare/cancel` */
export async function handleRemoteCloudflareCancel(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cloudflare-cancel' }));
}

/** `DELETE /api/remote/host/cloudflare` */
export async function handleRemoteCloudflareTurnOff(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cloudflare-turn-off' }));
}

/** `GET /api/remote/host/cloudflare/address` */
export async function handleRemoteCloudflareAddress(ctx: RemoteApiContext, req: ApiRequest): Promise<unknown> {
  noBody(requireBody(req));
  return unwrapRemoteResult(await requireRemoteControl(ctx)({ action: 'cloudflare-address' }));
}

/** `GET /api/remote/fs` */
export async function handleRemoteFs(_ctx: RemoteApiContext, req: ApiRequest): Promise<RemoteFsListResponse> {
  noBody(requireBody(req));
  return listRemoteDirectory(req.query.get('path') ?? undefined, req.query.get('hidden') === '1');
}

interface RemoteRouteEntry {
  method: string;
  segments: readonly string[];
  handler: RemoteHandler;
  successStatus?: number;
}

const REMOTE_ROUTES: readonly RemoteRouteEntry[] = [
  { method: 'GET', segments: ['api', 'remote', 'state'], handler: handleRemoteState },
  { method: 'PUT', segments: ['api', 'remote', 'host'], handler: handleRemoteHostUpdate },
  { method: 'POST', segments: ['api', 'remote', 'host', 'pair', 'start'], handler: handleRemotePairStart },
  { method: 'POST', segments: ['api', 'remote', 'host', 'pair', 'cancel'], handler: handleRemotePairCancel },
  {
    method: 'POST',
    segments: ['api', 'remote', 'host', 'pair', 'requests', ':id', 'approve'],
    handler: handleRemotePairRequestApprove,
  },
  {
    method: 'POST',
    segments: ['api', 'remote', 'host', 'pair', 'requests', ':id', 'deny'],
    handler: handleRemotePairRequestDeny,
  },
  { method: 'DELETE', segments: ['api', 'remote', 'host', 'devices', ':id'], handler: handleRemoteRevokeDevice },
  { method: 'POST', segments: ['api', 'remote', 'discover'], handler: handleRemoteDiscover },
  { method: 'POST', segments: ['api', 'remote', 'pair'], handler: handleRemotePairHost },
  { method: 'POST', segments: ['api', 'remote', 'pair', 'request'], handler: handleRemoteRequestPair },
  { method: 'POST', segments: ['api', 'remote', 'pair', 'request', 'cancel'], handler: handleRemoteCancelPairRequest },
  { method: 'POST', segments: ['api', 'remote', 'pair', 'request', 'clear'], handler: handleRemoteClearPairRequest },
  { method: 'POST', segments: ['api', 'remote', 'hosts', 'manual'], handler: handleRemoteAddManualHost },
  { method: 'DELETE', segments: ['api', 'remote', 'hosts', ':id'], handler: handleRemoteForgetHost },
  { method: 'GET', segments: ['api', 'remote', 'hosts', ':hostId', 'host'], handler: handleManagedHost },
  { method: 'GET', segments: ['api', 'remote', 'hosts', ':hostId', 'models'], handler: handleManagedModels },
  { method: 'GET', segments: ['api', 'remote', 'hosts', ':hostId', 'catalog'], handler: handleManagedCatalog },
  {
    method: 'GET',
    segments: ['api', 'remote', 'hosts', ':hostId', 'catalog', 'updates'],
    handler: handleManagedCatalogUpdates,
  },
  { method: 'GET', segments: ['api', 'remote', 'hosts', ':hostId', 'downloads'], handler: handleManagedDownloads },
  {
    method: 'POST',
    segments: ['api', 'remote', 'hosts', ':hostId', 'downloads'],
    handler: handleManagedDownloadStart,
    successStatus: 202,
  },
  {
    method: 'DELETE',
    segments: ['api', 'remote', 'hosts', ':hostId', 'downloads', ':id'],
    handler: handleManagedDownloadCancel,
  },
  {
    method: 'POST',
    segments: ['api', 'remote', 'hosts', ':hostId', 'engine', 'start'],
    handler: handleManagedEngineStart,
  },
  {
    method: 'POST',
    segments: ['api', 'remote', 'hosts', ':hostId', 'engine', 'stop'],
    handler: handleManagedEngineStop,
  },
  { method: 'POST', segments: ['api', 'remote', 'connect'], handler: handleRemoteConnect },
  { method: 'GET', segments: ['api', 'remote', 'fs'], handler: handleRemoteFs },
  { method: 'POST', segments: ['api', 'remote', 'host', 'cloudflare', 'set-up'], handler: handleRemoteCloudflareSetUp },
  { method: 'POST', segments: ['api', 'remote', 'host', 'cloudflare', 'token'], handler: handleRemoteCloudflareToken },
  {
    method: 'POST',
    segments: ['api', 'remote', 'host', 'cloudflare', 'sign-in'],
    handler: handleRemoteCloudflareSignIn,
  },
  { method: 'POST', segments: ['api', 'remote', 'host', 'cloudflare', 'retry'], handler: handleRemoteCloudflareRetry },
  {
    method: 'POST',
    segments: ['api', 'remote', 'host', 'cloudflare', 'pick-account'],
    handler: handleRemoteCloudflarePickAccount,
  },
  {
    method: 'POST',
    segments: ['api', 'remote', 'host', 'cloudflare', 'cancel'],
    handler: handleRemoteCloudflareCancel,
  },
  { method: 'DELETE', segments: ['api', 'remote', 'host', 'cloudflare'], handler: handleRemoteCloudflareTurnOff },
  {
    method: 'GET',
    segments: ['api', 'remote', 'host', 'cloudflare', 'address'],
    handler: handleRemoteCloudflareAddress,
  },
];

function matchRemoteSegments(pattern: readonly string[], segments: readonly string[]): Record<string, string> | null {
  if (pattern.length !== segments.length) return null;
  const params: Record<string, string> = {};
  for (let i = 0; i < pattern.length; i++) {
    const pat = pattern[i]!;
    if (pat.startsWith(':')) {
      try {
        params[pat.slice(1)] = decodeURIComponent(segments[i]!);
      } catch {
        throw ApiError.badRequest(`Malformed percent-escape in path segment "${segments[i]}"`);
      }
    } else if (pat !== segments[i]) {
      return null;
    }
  }
  return params;
}

function shapeMatches(pattern: readonly string[], segments: readonly string[]): boolean {
  if (pattern.length !== segments.length) return false;
  for (let i = 0; i < pattern.length; i++) {
    if (!pattern[i]!.startsWith(':') && pattern[i] !== segments[i]) return false;
  }
  return true;
}

/**
 * Self-contained dispatcher for `/api/remote/*` calls (used directly by MAIN's Remote Control bridge when
 * answering local `/api/remote/*` calls without forwarding them to a remote host).
 */
export async function handleRemoteApiCall(ctx: RemoteApiContext, request: ApiCall): Promise<ApiResponse> {
  let url: URL;
  try {
    url = new URL(request.path, 'http://localhost');
  } catch {
    return failure('E_BAD_REQUEST', `Malformed request path ${request.path}`);
  }
  if (url.origin !== 'http://localhost') {
    return failure('E_BAD_REQUEST', `Malformed request path ${request.path}`);
  }
  const segments = url.pathname.split('/').filter((s) => s.length > 0);
  let pathMatched = false;

  try {
    for (const route of REMOTE_ROUTES) {
      if (route.method !== request.method) {
        if (shapeMatches(route.segments, segments)) pathMatched = true;
        continue;
      }
      const params = matchRemoteSegments(route.segments, segments);
      if (params === null) continue;
      const req: ApiRequest = {
        method: request.method,
        path: url.pathname,
        query: url.searchParams,
        params,
        body: request.body ?? null,
        ...(request.bodyError !== undefined ? { bodyError: request.bodyError } : {}),
      };
      return { ok: true, status: route.successStatus ?? 200, body: await route.handler(ctx, req) };
    }
  } catch (err) {
    return toFailure(err);
  }

  if (pathMatched) {
    return failure('E_METHOD_NOT_ALLOWED', `Method ${request.method} not allowed for ${url.pathname}`);
  }
  return failure('E_NOT_FOUND', `No route matches ${request.method} ${url.pathname}`);
}
