/**
 * Export for debug. The session routes run on the database worker, which reads the session files and writes the zip
 * with synchronous fs; the transport thread puts in what only it holds (the app's secrets, this computer's names, the
 * setup) before the call goes there (`runtime.ts`). The model check runs on the transport thread (`model-check.ts`);
 * it reads its text from the worker through a route a page never reaches. Show in Finder is a message to MAIN.
 */

import { isAbsolute } from 'node:path';

import { assertSessionIdShape, SessionWriteError } from '../../agent-sessions/writes.js';
import { workIds } from '../../chat/index-file.js';
import { SnapshotTooLargeError } from '../../export/collect.js';
import { AGENT_KINDS } from '../../export/detect.js';
import {
  checkText,
  personalScan,
  saveExport,
  scanSnapshot,
  takeSnapshot,
  type EngineFacts,
  type EngineProcessFacts,
  type EngineProcessLoadFacts,
  type EngineProcessModelFacts,
  type ExportHostGpu,
  type ExportHostInput,
  type ExportKeys,
  type NativeErrorLogCapture,
  type SetupFacts,
} from '../../export/export.js';
import {
  EXPORT_EXPIRED,
  EXPORT_GROUPS,
  EXPORT_TOO_LARGE,
  EXTRA_MAX,
  EXTRA_TEXT_MAX,
  FINDINGS_SHOWN_MAX,
  isExportGroup,
  NO_REVEAL,
  CHECK_NO_MODEL,
  type ExportCheckRun,
  type ExportCheckStarted,
  type ExportCheckState,
  type ExportExtra,
  type ExportSaveBody,
  type ExportScanResponse,
  type ExportSaveResponse,
} from '../../export/types.js';
import { ZipTooLargeError } from '../../export/zip.js';
import { requireBody, type ApiRequest, type MainApiContext, type WorkerApiContext } from '../context.js';
import { ApiError } from '../errors.js';
import { refusePersonalSession } from './sessions.js';

/** The patterns `routePatternFor` gives the two session routes. */
export const EXPORT_SCAN_ROUTE = 'POST /api/sessions/:id/export/scan';
export const EXPORT_SAVE_ROUTE = 'POST /api/sessions/:id/export';
/** The model check's text, for the transport thread only: `runtime.ts` refuses it from a page. */
export const EXPORT_CHECK_TEXT_ROUTE = 'POST /api/sessions/:id/export/check-text';
export const EXPORT_CHECK_ROUTE = 'POST /api/sessions/:id/export/check';
export const MODEL_NAME_MAX = 256;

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

function readCheckRun(value: unknown): ExportCheckRun | null | 'bad' {
  if (value === null) return null;
  if (!isRecord(value) || !exactKeys(value, ['model', 'share'])) return 'bad';
  const { model, share } = value;
  if (typeof model !== 'string' || model.length === 0 || model.length > MODEL_NAME_MAX) return 'bad';
  if (typeof share !== 'number' || !Number.isFinite(share) || share < 0 || share > 1) return 'bad';
  return { model, share };
}

/** `{snapshot, contents, keep, extra, check}` exactly, or the sentence a 400 says. */
export function readExportSaveBody(body: unknown): ExportSaveBody | string {
  const shape = 'Expected {"snapshot", "contents", "keep", "extra", "check"}.';
  if (!isRecord(body) || !exactKeys(body, ['snapshot', 'contents', 'keep', 'extra', 'check'])) return shape;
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
  const check = readCheckRun(body.check);
  if (check === 'bad') return 'check must be null or {"model", "share"}.';
  return { snapshot: body.snapshot, contents: contents as ExportSaveBody['contents'], keep, extra, check };
}

/** `{snapshot}` exactly: the scan a model check reads. */
export function readSnapshotBody(body: unknown): string | null {
  if (!isRecord(body) || !exactKeys(body, ['snapshot'])) return null;
  return typeof body.snapshot === 'string' && isSnapshotId(body.snapshot) ? body.snapshot : null;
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

function allowedKeys(value: Record<string, unknown>, allowed: readonly string[]): boolean {
  return Object.keys(value).every((key) => allowed.includes(key));
}

function readHostGpu(value: unknown): ExportHostGpu | null | 'bad' {
  if (value === undefined || value === null) return null;
  if (!isRecord(value) || !allowedKeys(value, ['backend', 'totalMemoryBytes', 'isUnifiedMemory'])) return 'bad';
  if (typeof value.backend !== 'string' || value.backend.length === 0 || !isFin(value.totalMemoryBytes)) return 'bad';
  if (value.isUnifiedMemory !== undefined && typeof value.isUnifiedMemory !== 'boolean') return 'bad';
  return {
    backend: value.backend,
    totalMemoryBytes: value.totalMemoryBytes,
    ...(value.isUnifiedMemory === undefined ? {} : { isUnifiedMemory: value.isUnifiedMemory }),
  };
}

function readSetup(value: unknown): SetupFacts | null {
  if (!isRecord(value)) return null;
  const { portato, platform, release, arch, chip, memoryBytes, diskFreeBytes, gpu, agent, models, browser } = value;
  if (typeof portato !== 'string' || typeof platform !== 'string' || typeof release !== 'string') return null;
  if (typeof arch !== 'string' || !stringOrNull(chip) || !stringOrNull(agent)) return null;
  if (memoryBytes !== null && typeof memoryBytes !== 'number') return null;
  if (diskFreeBytes !== undefined && !finOrNull(diskFreeBytes)) return null;
  const parsedGpu = readHostGpu(gpu);
  if (parsedGpu === 'bad') return null;
  if (!Array.isArray(models)) return null;
  if (
    browser !== undefined &&
    (!isRecord(browser) || !exactKeys(browser, ['available']) || typeof browser.available !== 'boolean')
  ) {
    return null;
  }
  return value as unknown as SetupFacts;
}

function readKeys(value: unknown): ExportKeys | null {
  if (!isRecord(value) || !exactKeys(value, ['needles', 'complete'])) return null;
  const { needles, complete } = value;
  if (!Array.isArray(needles) || !needles.every((n) => typeof n === 'string') || typeof complete !== 'boolean') {
    return null;
  }
  return { needles: needles as string[], complete };
}

function isFin(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function finOrNull(value: unknown): value is number | null {
  return value === null || isFin(value);
}

function boolOrNull(value: unknown): value is boolean | null {
  return value === null || typeof value === 'boolean';
}

const ENGINE_MODEL_KEYS = [
  'name',
  'modelType',
  'ctxWindow',
  'paged',
  'maxConcurrent',
  'loadedAt',
  'loadMs',
  'inFlight',
  'queued',
  'queueLimit',
  'pool',
  'experts',
  'images',
] as const;

const ENGINE_PROCESS_REQUIRED_KEYS = [
  'status',
  'ageMs',
  'pid',
  'startedAt',
  'host',
  'version',
  'formFactor',
  'persistPagedCache',
  'coldCapture',
  'health',
  'mem',
  'governor',
  'rates',
  'counters',
  'models',
] as const;

const ENGINE_PROCESS_ALLOWED_KEYS = [
  ...ENGINE_PROCESS_REQUIRED_KEYS,
  'backend',
  'gpuName',
  'gpuCoreCount',
  'appleGpuGen',
  'metalNax',
  'cudaSmMajor',
  'cudaSmMinor',
  'isUnifiedMemory',
  'mlxVersion',
  'work',
  'loading',
  'unhealthyModels',
  'lastLoad',
] as const;

const ENGINE_MEM_REQUIRED_KEYS = ['active', 'peak', 'cache', 'wiredLimit', 'rss'] as const;
const ENGINE_MEM_OPTIONAL_KEYS = [
  'kvPool',
  'physFootprint',
  'peakPhysFootprint',
  'swapUsed',
  'swapTotal',
  'diskReadBytes',
  'memorystatusLevel',
  'freeVramBytes',
] as const;
const ENGINE_MEM_ALLOWED_KEYS = [...ENGINE_MEM_REQUIRED_KEYS, ...ENGINE_MEM_OPTIONAL_KEYS] as const;
const WORK_MS_KEYS = ['loading', 'waiting', 'prepare', 'prefill', 'decode', 'running'] as const;
const NATIVE_ERROR_LOG_TEXT_MAX = 128 * 1024;

function readEngineProcessModel(value: unknown): EngineProcessModelFacts | null {
  if (!isRecord(value) || !exactKeys(value, ENGINE_MODEL_KEYS)) return null;
  const {
    name,
    modelType,
    ctxWindow,
    paged,
    maxConcurrent,
    loadedAt,
    loadMs,
    inFlight,
    queued,
    queueLimit,
    pool,
    experts,
    images,
  } = value;
  if (typeof name !== 'string' || typeof modelType !== 'string') return null;
  if (!isFin(ctxWindow) || typeof paged !== 'boolean' || !isFin(maxConcurrent)) return null;
  if (!finOrNull(loadedAt) || !finOrNull(loadMs) || !isFin(inFlight) || !isFin(queued) || !finOrNull(queueLimit)) {
    return null;
  }
  if (!boolOrNull(images)) return null;
  let parsedPool: EngineProcessModelFacts['pool'] = null;
  if (pool !== null) {
    if (
      !isRecord(pool) ||
      !exactKeys(pool, ['at', 'blockCapacity', 'allocatedBlocks', 'freeBlocks', 'reclaimableBlocks'])
    ) {
      return null;
    }
    if (
      !isFin(pool.at) ||
      !isFin(pool.blockCapacity) ||
      !isFin(pool.allocatedBlocks) ||
      !isFin(pool.freeBlocks) ||
      !isFin(pool.reclaimableBlocks)
    ) {
      return null;
    }
    parsedPool = {
      at: pool.at,
      blockCapacity: pool.blockCapacity,
      allocatedBlocks: pool.allocatedBlocks,
      freeBlocks: pool.freeBlocks,
      reclaimableBlocks: pool.reclaimableBlocks,
    };
  }
  let parsedExperts: EngineProcessModelFacts['experts'] = null;
  if (experts !== null) {
    if (!isRecord(experts) || !exactKeys(experts, ['inMemory', 'total', 'streaming'])) return null;
    if (!isFin(experts.inMemory) || !isFin(experts.total) || typeof experts.streaming !== 'boolean') return null;
    parsedExperts = { inMemory: experts.inMemory, total: experts.total, streaming: experts.streaming };
  }
  return {
    name,
    modelType,
    ctxWindow,
    paged,
    maxConcurrent,
    loadedAt,
    loadMs,
    inFlight,
    queued,
    queueLimit,
    pool: parsedPool,
    experts: parsedExperts,
    images,
  };
}

function readEngineProcess(value: unknown): EngineProcessFacts | null {
  if (!isRecord(value) || !allowedKeys(value, ENGINE_PROCESS_ALLOWED_KEYS)) return null;
  for (const reqKey of ENGINE_PROCESS_REQUIRED_KEYS) {
    if (!(reqKey in value)) return null;
  }
  const {
    status,
    ageMs,
    pid,
    startedAt,
    host,
    version,
    backend,
    gpuName,
    gpuCoreCount,
    appleGpuGen,
    metalNax,
    cudaSmMajor,
    cudaSmMinor,
    isUnifiedMemory,
    mlxVersion,
    formFactor,
    persistPagedCache,
    coldCapture,
    health,
    mem,
    governor,
    work,
    loading,
    unhealthyModels,
    lastLoad,
    rates,
    counters,
    models,
  } = value;
  if (
    typeof status !== 'string' ||
    !isFin(ageMs) ||
    !isFin(pid) ||
    !isFin(startedAt) ||
    typeof host !== 'string' ||
    typeof version !== 'string' ||
    !stringOrNull(formFactor) ||
    !boolOrNull(persistPagedCache) ||
    typeof health !== 'string'
  ) {
    return null;
  }
  if (backend !== undefined && typeof backend !== 'string') return null;
  if (gpuName !== undefined && typeof gpuName !== 'string') return null;
  if (gpuCoreCount !== undefined && !isFin(gpuCoreCount)) return null;
  if (appleGpuGen !== undefined && !isFin(appleGpuGen)) return null;
  if (metalNax !== undefined && typeof metalNax !== 'boolean') return null;
  if (cudaSmMajor !== undefined && !isFin(cudaSmMajor)) return null;
  if (cudaSmMinor !== undefined && !isFin(cudaSmMinor)) return null;
  if (isUnifiedMemory !== undefined && typeof isUnifiedMemory !== 'boolean') return null;
  if (mlxVersion !== undefined && typeof mlxVersion !== 'string') return null;

  let parsedColdCapture: EngineProcessFacts['coldCapture'] = null;
  if (coldCapture !== null) {
    if (!isRecord(coldCapture) || !exactKeys(coldCapture, ['blocks', 'ms'])) return null;
    if (!isFin(coldCapture.blocks) || !isFin(coldCapture.ms)) return null;
    parsedColdCapture = { blocks: coldCapture.blocks, ms: coldCapture.ms };
  }
  if (!isRecord(mem) || !allowedKeys(mem, ENGINE_MEM_ALLOWED_KEYS)) return null;
  if (!isFin(mem.active) || !isFin(mem.peak) || !isFin(mem.cache) || !isFin(mem.wiredLimit) || !isFin(mem.rss)) {
    return null;
  }
  const parsedMem: EngineProcessFacts['mem'] = {
    active: mem.active,
    peak: mem.peak,
    cache: mem.cache,
    wiredLimit: mem.wiredLimit,
    rss: mem.rss,
  };
  for (const key of ENGINE_MEM_OPTIONAL_KEYS) {
    const v = mem[key];
    if (v !== undefined) {
      if (!isFin(v)) return null;
      parsedMem[key] = v;
    }
  }
  let parsedGovernor: EngineProcessFacts['governor'] = null;
  if (governor !== null) {
    if (
      !isRecord(governor) ||
      !exactKeys(governor, [
        'pressure',
        'hostPressure',
        'growthAllowed',
        'hostSpareBytes',
        'hostSpareReserveBytes',
        'hostHeadroomBytes',
        'publicationsRefused',
        'diskStatePublications',
        'deniedReservations',
        'metalOutOfMemory',
      ])
    ) {
      return null;
    }
    if (
      typeof governor.pressure !== 'string' ||
      typeof governor.hostPressure !== 'string' ||
      typeof governor.growthAllowed !== 'boolean' ||
      !finOrNull(governor.hostSpareBytes) ||
      !isFin(governor.hostSpareReserveBytes) ||
      !finOrNull(governor.hostHeadroomBytes) ||
      !isFin(governor.publicationsRefused) ||
      !isFin(governor.diskStatePublications) ||
      !isFin(governor.deniedReservations) ||
      !isFin(governor.metalOutOfMemory)
    ) {
      return null;
    }
    parsedGovernor = {
      pressure: governor.pressure,
      hostPressure: governor.hostPressure,
      growthAllowed: governor.growthAllowed,
      hostSpareBytes: governor.hostSpareBytes,
      hostSpareReserveBytes: governor.hostSpareReserveBytes,
      hostHeadroomBytes: governor.hostHeadroomBytes,
      publicationsRefused: governor.publicationsRefused,
      diskStatePublications: governor.diskStatePublications,
      deniedReservations: governor.deniedReservations,
      metalOutOfMemory: governor.metalOutOfMemory,
    };
  }
  let parsedWork: EngineProcessFacts['work'];
  if (work !== undefined) {
    if (!isRecord(work) || !exactKeys(work, ['ms']) || !isRecord(work.ms) || !exactKeys(work.ms, WORK_MS_KEYS)) {
      return null;
    }
    if (
      !isFin(work.ms.loading) ||
      !isFin(work.ms.waiting) ||
      !isFin(work.ms.prepare) ||
      !isFin(work.ms.prefill) ||
      !isFin(work.ms.decode) ||
      !isFin(work.ms.running)
    ) {
      return null;
    }
    parsedWork = {
      ms: {
        loading: work.ms.loading,
        waiting: work.ms.waiting,
        prepare: work.ms.prepare,
        prefill: work.ms.prefill,
        decode: work.ms.decode,
        running: work.ms.running,
      },
    };
  }
  let parsedLoading: EngineProcessLoadFacts[] | undefined;
  if (loading !== undefined) {
    if (!Array.isArray(loading)) return null;
    parsedLoading = [];
    for (const item of loading) {
      if (!isRecord(item) || !exactKeys(item, ['model', 'startedAt', 'phase', 'stepsDone', 'steps'])) return null;
      if (
        typeof item.model !== 'string' ||
        !isFin(item.startedAt) ||
        typeof item.phase !== 'string' ||
        !finOrNull(item.stepsDone) ||
        !finOrNull(item.steps)
      ) {
        return null;
      }
      parsedLoading.push({
        model: item.model,
        startedAt: item.startedAt,
        phase: item.phase,
        stepsDone: item.stepsDone,
        steps: item.steps,
      });
    }
  }
  let parsedUnhealthy: Array<{ name: string; reason: string }> | undefined;
  if (unhealthyModels !== undefined) {
    if (!Array.isArray(unhealthyModels)) return null;
    parsedUnhealthy = [];
    for (const item of unhealthyModels) {
      if (!isRecord(item) || !exactKeys(item, ['name', 'reason'])) return null;
      if (typeof item.name !== 'string' || typeof item.reason !== 'string') return null;
      parsedUnhealthy.push({ name: item.name, reason: item.reason });
    }
  }
  let parsedLastLoad: EngineProcessFacts['lastLoad'];
  if (lastLoad !== undefined) {
    if (!isRecord(lastLoad) || !allowedKeys(lastLoad, ['label', 'startedAt', 'finishedAt', 'ok', 'error'])) return null;
    if (typeof lastLoad.label !== 'string' || !isFin(lastLoad.startedAt)) return null;
    if (lastLoad.finishedAt !== undefined && !isFin(lastLoad.finishedAt)) return null;
    if (lastLoad.ok !== undefined && typeof lastLoad.ok !== 'boolean') return null;
    if (lastLoad.error !== undefined && typeof lastLoad.error !== 'string') return null;
    parsedLastLoad = {
      label: lastLoad.label,
      startedAt: lastLoad.startedAt,
      ...(lastLoad.finishedAt !== undefined ? { finishedAt: lastLoad.finishedAt } : {}),
      ...(lastLoad.ok !== undefined ? { ok: lastLoad.ok } : {}),
      ...(lastLoad.error !== undefined ? { error: lastLoad.error } : {}),
    };
  }
  if (!isRecord(rates) || !exactKeys(rates, ['windowMs', 'outputTps', 'prefillTps'])) return null;
  if (!isFin(rates.windowMs) || !finOrNull(rates.outputTps) || !finOrNull(rates.prefillTps)) return null;
  if (!isRecord(counters) || !exactKeys(counters, ['ok', 'error', 'cancelled', 'outputTokens', 'loads', 'rejected'])) {
    return null;
  }
  if (
    !isFin(counters.ok) ||
    !isFin(counters.error) ||
    !isFin(counters.cancelled) ||
    !isFin(counters.outputTokens) ||
    !isFin(counters.loads) ||
    !isFin(counters.rejected)
  ) {
    return null;
  }
  if (!Array.isArray(models)) return null;
  const parsedModels: EngineProcessModelFacts[] = [];
  for (const item of models) {
    const model = readEngineProcessModel(item);
    if (model === null) return null;
    parsedModels.push(model);
  }
  return {
    status,
    ageMs,
    pid,
    startedAt,
    host,
    version,
    ...(backend !== undefined ? { backend } : {}),
    ...(gpuName !== undefined ? { gpuName } : {}),
    ...(gpuCoreCount !== undefined ? { gpuCoreCount } : {}),
    ...(appleGpuGen !== undefined ? { appleGpuGen } : {}),
    ...(metalNax !== undefined ? { metalNax } : {}),
    ...(cudaSmMajor !== undefined ? { cudaSmMajor } : {}),
    ...(cudaSmMinor !== undefined ? { cudaSmMinor } : {}),
    ...(isUnifiedMemory !== undefined ? { isUnifiedMemory } : {}),
    ...(mlxVersion !== undefined ? { mlxVersion } : {}),
    formFactor,
    persistPagedCache,
    coldCapture: parsedColdCapture,
    health,
    mem: parsedMem,
    governor: parsedGovernor,
    ...(parsedWork !== undefined ? { work: parsedWork } : {}),
    ...(parsedLoading !== undefined ? { loading: parsedLoading } : {}),
    ...(parsedUnhealthy !== undefined ? { unhealthyModels: parsedUnhealthy } : {}),
    ...(parsedLastLoad !== undefined ? { lastLoad: parsedLastLoad } : {}),
    rates: { windowMs: rates.windowMs, outputTps: rates.outputTps, prefillTps: rates.prefillTps },
    counters: {
      ok: counters.ok,
      error: counters.error,
      cancelled: counters.cancelled,
      outputTokens: counters.outputTokens,
      loads: counters.loads,
      rejected: counters.rejected,
    },
    models: parsedModels,
  };
}

function readEngine(value: unknown): EngineFacts | null | 'bad' {
  if (value === null) return null;
  if (!isRecord(value) || !exactKeys(value, ['status', 'supervisor', 'processes'])) return 'bad';
  if (typeof value.status !== 'string') return 'bad';
  if (value.supervisor !== null && !isRecord(value.supervisor)) return 'bad';
  if (!Array.isArray(value.processes)) return 'bad';
  const processes: EngineProcessFacts[] = [];
  for (const item of value.processes) {
    const proc = readEngineProcess(item);
    if (proc === null) return 'bad';
    processes.push(proc);
  }
  return {
    status: value.status,
    supervisor: value.supervisor as EngineFacts['supervisor'],
    processes,
  };
}

function readNativeErrorLog(value: unknown): NativeErrorLogCapture | null | 'bad' {
  if (value === undefined || value === null) return null;
  if (!isRecord(value) || !exactKeys(value, ['text', 'bytes', 'limit', 'truncated'])) return 'bad';
  if (
    typeof value.text !== 'string' ||
    value.text.length > NATIVE_ERROR_LOG_TEXT_MAX ||
    !isFin(value.bytes) ||
    value.bytes < 0 ||
    !isFin(value.limit) ||
    value.limit <= 0 ||
    typeof value.truncated !== 'boolean'
  ) {
    return 'bad';
  }
  return { text: value.text, bytes: value.bytes, limit: value.limit, truncated: value.truncated };
}

/** The transport thread's part of a scan call; a page never sends one (`runtime.ts` replaces the body). */
function readHostInput(body: unknown): ExportHostInput | null {
  if (!isRecord(body) || !exactKeys(body, ['host']) || !isRecord(body.host)) return null;
  const { needles, keysComplete, names, setup } = body.host;
  if (!Array.isArray(needles) || !needles.every((n) => typeof n === 'string')) return null;
  if (typeof keysComplete !== 'boolean') return null;
  const engine = readEngine(body.host.engine);
  if (engine === 'bad') return null;
  const nativeErrorLog = readNativeErrorLog(body.host.nativeErrorLog);
  if (nativeErrorLog === 'bad') return null;
  if (!isRecord(names) || typeof names.home !== 'string' || !stringOrNull(names.user) || !stringOrNull(names.host)) {
    return null;
  }
  const facts = readSetup(setup);
  if (facts === null) return null;
  return {
    needles: needles as string[],
    keysComplete,
    names: { home: names.home, user: names.user as string | null, host: names.host as string | null },
    setup: facts,
    engine,
    ...(nativeErrorLog !== null ? { nativeErrorLog } : {}),
  };
}

/** `POST /api/sessions/:id/export/scan`: the snapshot and its findings. The check's model is added by the host. */
export async function handleExportScan(
  ctx: WorkerApiContext,
  req: ApiRequest,
): Promise<Omit<ExportScanResponse, 'check'>> {
  const id = sessionIdParam(req.params.id);
  const host = readHostInput(requireBody(req));
  if (host === null) throw ApiError.badRequest('This request takes no body.');
  refusePersonalSession(ctx, id);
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
        contextSizesDir: ctx.contextSizesDir,
        composerDir: ctx.composerDir,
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
  const scan = await scanSnapshot(snapshot, personalScan(ctx.modelsDir));
  store.put(snapshot);
  return scan;
}

/** `POST /api/sessions/:id/export`: the zip of the snapshot with the user's choices, in the save folder. */
export async function handleExportSave(
  ctx: WorkerApiContext,
  req: ApiRequest,
): Promise<Omit<ExportSaveResponse, 'canReveal'>> {
  const id = sessionIdParam(req.params.id);
  // `runtime.ts` sends the page's choice with the keys it read again.
  const outer = requireBody(req);
  if (!isRecord(outer) || !exactKeys(outer, ['choice', 'keys']))
    throw ApiError.badRequest('Expected {"choice", "keys"}.');
  const body = readExportSaveBody(outer.choice);
  if (typeof body === 'string') throw ApiError.badRequest(body);
  const keys = readKeys(outer.keys);
  if (keys === null) throw ApiError.badRequest('keys must be {"needles", "complete"}.');
  const store = ctx.exportSnapshots;
  if (store === undefined || ctx.exportDir === undefined) {
    throw ApiError.unavailable('Export for debug is not available.');
  }
  const snapshot = store.get(body.snapshot);
  if (snapshot === null || snapshot.sessionId !== id) {
    throw ApiError.conflict('This export is too old. Open it again.', EXPORT_EXPIRED);
  }
  try {
    return await saveExport(snapshot, body, keys, ctx.exportDir, Date.now());
  } catch (err) {
    if (err instanceof ZipTooLargeError) {
      throw new ApiError('E_PAYLOAD_TOO_LARGE', 'The zip is over 50 MB. Leave out some contents.', EXPORT_TOO_LARGE);
    }
    throw ApiError.internal('The zip could not be saved.');
  }
}

/** `POST /api/sessions/:id/export/check-text {snapshot}`: the redacted text and model of a scan, for the model check. */
export async function handleExportCheckText(
  ctx: WorkerApiContext,
  req: ApiRequest,
): Promise<{ text: string; total: number; model: string | null }> {
  const id = sessionIdParam(req.params.id);
  const snapshotId = readSnapshotBody(requireBody(req));
  if (snapshotId === null) throw ApiError.badRequest('Expected {"snapshot"}.');
  const snapshot = ctx.exportSnapshots?.get(snapshotId) ?? null;
  if (snapshot === null || snapshot.sessionId !== id) {
    throw ApiError.conflict('This export is too old. Open it again.', EXPORT_EXPIRED);
  }
  return { ...(await checkText(snapshot)), model: snapshot.model };
}

function checkIdParam(value: string | undefined): string {
  if (value === undefined || !isSnapshotId(value)) throw ApiError.badRequest('Expected a check id.');
  return value;
}

/** `POST /api/sessions/:id/export/check {snapshot}`: starts a model check of the scan; 409 `no-model` with none loaded. */
export async function handleExportCheckStart(
  ctx: Pick<MainApiContext, 'exportChecks'>,
  req: ApiRequest,
): Promise<ExportCheckStarted> {
  const id = sessionIdParam(req.params.id);
  const snapshot = readSnapshotBody(requireBody(req));
  if (snapshot === null) throw ApiError.badRequest('Expected {"snapshot"}.');
  if (ctx.exportChecks === undefined) throw ApiError.unavailable('The model check is not available.');
  const started = await ctx.exportChecks.start(id, snapshot);
  if (started === 'expired') throw ApiError.conflict('This export is too old. Open it again.', EXPORT_EXPIRED);
  if (started === null) throw ApiError.conflict('No chat model is loaded.', CHECK_NO_MODEL);
  return started;
}

/** `GET /api/sessions/:id/export/check/:check`: how a model check stands. */
export function handleExportCheckState(ctx: Pick<MainApiContext, 'exportChecks'>, req: ApiRequest): ExportCheckState {
  const id = sessionIdParam(req.params.id);
  const state = ctx.exportChecks?.get(id, checkIdParam(req.params.check)) ?? null;
  if (state === null) throw ApiError.notFound('No such check.');
  return state;
}

/** `DELETE /api/sessions/:id/export/check/:check`: stops a model check; its socket to the engine closes. */
export function handleExportCheckCancel(
  ctx: Pick<MainApiContext, 'exportChecks'>,
  req: ApiRequest,
): { cancelled: boolean } {
  const id = sessionIdParam(req.params.id);
  return { cancelled: ctx.exportChecks?.cancel(id, checkIdParam(req.params.check)) ?? false };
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
