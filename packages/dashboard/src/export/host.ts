/**
 * The transport thread's part of an export: every key and token the app can know of (they are always redacted) and
 * whether every store answered, this computer's names, the setup facts and the engine's supervisor. The worker gets
 * them in the scan call and keeps them with the snapshot; the keys are read again for the save.
 */

import { open, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { machineFacts } from '../chat/agent/about.js';
import { needleList } from '../chat/redact.js';
import type { RuntimeLive } from '../live.js';
import type { EngineFacts, ExportHostGpu, ExportHostInput, ExportKeys, NativeErrorLogCapture } from './export.js';
import { cutPaths, cutSecrets, scrubOf, scrubText, type Scrub, type ScrubSystem } from './scrub.js';

/** Environment variables that hold a GitHub or Hugging Face token. */
const TOKEN_ENV = ['GH_TOKEN', 'GITHUB_TOKEN', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'];
const TOKEN_FILE_MAX = 4096;
/** Shorter values are not taken as needles: they would cut plain words. */
const NEEDLE_MIN = 8;
/** Characters kept of a free line from the supervisor (a start failure, a native error). */
const FREE_LINE_MAX = 300;
/** Tail cap for `engine/native_errors.log`. */
export const NATIVE_ERROR_LOG_MAX_BYTES = 64 * 1024;

export interface ExportHostDeps {
  /** Provider keys (current and retired) and the inference token, and whether every store answered. */
  needles: () => Promise<{ needles: readonly string[]; complete: boolean }>;
  /** The GitHub CLI token the app holds now, if any. */
  githubToken: () => string | null;
  /** The environment Work's agent gets: its token variables count. */
  env: NodeJS.ProcessEnv;
  home: string;
  names: ScrubSystem;
  version: string;
  /** The engine's live state; it may fail. */
  live: () => Promise<RuntimeLive>;
  now?: () => number;
  /** Whether the desktop app's browser control is available. */
  browser?: () => { available: boolean };
  /** Free disk space on the models volume (`statfs`); null when unavailable. */
  diskFreeBytes?: () => Promise<number | null>;
  /** Cached host GPU capability probe (reused from the runtime's `hostGpu()`). */
  gpu?: () => Promise<ExportHostGpu | null>;
  /** Path to the native error log file (`MLX_NATIVE_ERROR_FILE` or supervisor generation log), if configured. */
  nativeErrorFile?: () => string | null | Promise<string | null>;
  /** The Chat host's models and agent version; null when it does not answer. */
  chatState: () => Promise<{
    agent: { tag: string | null };
    models: Array<{ id: string; format: string; variant: string; family: string | null; contextTokens: number | null }>;
  } | null>;
}

/**
 * The Hugging Face token file (`HF_TOKEN_PATH`, else `$HF_HOME/token`, else `~/.cache/huggingface/token`). `failed`:
 * the file is there but could not be read, so a token may exist that is not in the list.
 */
async function huggingFaceToken(env: NodeJS.ProcessEnv, home: string): Promise<{ token: string } | null | 'failed'> {
  const path = env.HF_TOKEN_PATH ?? join(env.HF_HOME ?? join(home, '.cache', 'huggingface'), 'token');
  let info;
  try {
    info = await stat(path);
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'ENOENT' ? null : 'failed';
  }
  try {
    // Opening a FIFO would hold a libuv pool thread for good.
    if (!info.isFile()) return null;
    const handle = await open(path, 'r');
    try {
      const info = await handle.stat();
      if (!info.isFile() || info.size > TOKEN_FILE_MAX) return null;
      const buffer = Buffer.alloc(info.size);
      await handle.read(buffer, 0, info.size, 0);
      const token = buffer.toString('utf8').trim();
      return token.length > 0 ? { token } : null;
    } finally {
      await handle.close();
    }
  } catch {
    return 'failed';
  }
}

/** Every key and token the app can know of now; `complete` is false when any store failed or did not answer. */
export async function exportKeys(
  deps: Pick<ExportHostDeps, 'needles' | 'githubToken' | 'env' | 'home'>,
): Promise<ExportKeys> {
  const [app, hf] = await Promise.all([
    deps.needles().catch(() => ({ needles: [] as readonly string[], complete: false })),
    huggingFaceToken(deps.env, deps.home),
  ]);
  const all = [...app.needles];
  const gh = deps.githubToken();
  if (gh !== null) all.push(gh);
  if (hf !== null && hf !== 'failed') all.push(hf.token);
  for (const name of TOKEN_ENV) {
    const value = deps.env[name];
    if (value !== undefined) all.push(value.trim());
  }
  return {
    needles: needleList(all.filter((n) => n.length >= NEEDLE_MIN)),
    complete: app.complete && hf !== 'failed',
  };
}

/** One line another program wrote: the app's secrets out, the home as `~`, names, paths and token shapes cut. */
function freeLine(raw: string, scrub: Scrub): string {
  let flat = '';
  for (const ch of raw.slice(0, FREE_LINE_MAX * 4)) {
    const code = ch.charCodeAt(0);
    flat += code < 32 || code === 127 ? ' ' : ch;
  }
  const text = cutSecrets(cutPaths(scrubText(flat, scrub)));
  return text.length > FREE_LINE_MAX ? `${text.slice(0, FREE_LINE_MAX - 1)}…` : text;
}

/** Reads up to the last `NATIVE_ERROR_LOG_MAX_BYTES` of a regular file (never opens a FIFO). */
async function readNativeErrorTail(path: string | null): Promise<NativeErrorLogCapture | null> {
  if (path === null || path.length === 0) return null;
  let info;
  try {
    info = await stat(path);
  } catch {
    return null;
  }
  if (!info.isFile()) return null;
  try {
    const handle = await open(path, 'r');
    try {
      const fstat = await handle.stat();
      if (!fstat.isFile() || fstat.size === 0) return null;
      const limit = NATIVE_ERROR_LOG_MAX_BYTES;
      const truncated = fstat.size > limit;
      const length = truncated ? limit : fstat.size;
      const offset = truncated ? fstat.size - limit : 0;
      const buffer = Buffer.alloc(length);
      let read = 0;
      while (read < length) {
        const res = await handle.read(buffer, read, length - read, offset + read);
        if (res.bytesRead === 0) break;
        read += res.bytesRead;
      }
      let text = buffer.subarray(0, read).toString('utf8');
      if (truncated) {
        const nl = text.indexOf('\n');
        if (nl !== -1 && nl + 1 < text.length) text = text.slice(nl + 1);
        const omitted = Math.max(0, fstat.size - Buffer.byteLength(text, 'utf8'));
        text = `[Portato cut ${omitted} leading bytes from native_errors.log]\n${text}`;
      }
      return { text, bytes: fstat.size, limit, truncated };
    } finally {
      await handle.close();
    }
  } catch {
    return null;
  }
}

/** The supervisor's facts for `setup.json`: its state, last exit, restarts and its last errors, scrubbed. */
export function engineFacts(live: RuntimeLive, scrub: Scrub, now: number): EngineFacts {
  const sup = live.supervisor;
  return {
    status: live.status,
    supervisor:
      sup === null
        ? null
        : {
            state: sup.state,
            generation: sup.generation,
            streak: sup.streak,
            shortLivedFailures: sup.shortLivedFailures,
            health: sup.healthStatus,
            lastExit:
              sup.lastExit === null
                ? null
                : {
                    verdict: sup.lastExit.verdict,
                    code: sup.lastExit.code,
                    signal: sup.lastExit.signal === null ? null : freeLine(sup.lastExit.signal, scrub),
                    ageMs: Math.max(0, now - sup.lastExit.atMs),
                  },
            nativeErrors: sup.nativeErrorsCapped ? `${sup.nativeErrorCount}+` : String(sup.nativeErrorCount),
            lastNativeError: sup.lastNativeErrorContext === null ? null : freeLine(sup.lastNativeErrorContext, scrub),
            lastNativeErrorAgeMs: sup.lastNativeErrorAt === null ? null : Math.max(0, now - sup.lastNativeErrorAt),
            startFailure: sup.failureReason === null ? null : freeLine(sup.failureReason, scrub),
          },
    processes: live.processes.map((proc) => ({
      status: proc.status,
      ageMs: proc.ageMs,
      pid: proc.pid,
      startedAt: proc.startedAt,
      host: proc.host,
      version: proc.version,
      ...(proc.backend !== undefined ? { backend: proc.backend } : {}),
      ...(proc.gpuName !== undefined ? { gpuName: proc.gpuName } : {}),
      ...(proc.gpuCoreCount !== undefined ? { gpuCoreCount: proc.gpuCoreCount } : {}),
      ...(proc.appleGpuGen !== undefined ? { appleGpuGen: proc.appleGpuGen } : {}),
      ...(proc.metalNax !== undefined ? { metalNax: proc.metalNax } : {}),
      ...(proc.cudaSmMajor !== undefined ? { cudaSmMajor: proc.cudaSmMajor } : {}),
      ...(proc.cudaSmMinor !== undefined ? { cudaSmMinor: proc.cudaSmMinor } : {}),
      ...(proc.isUnifiedMemory !== undefined ? { isUnifiedMemory: proc.isUnifiedMemory } : {}),
      ...(proc.mlxVersion !== undefined ? { mlxVersion: proc.mlxVersion } : {}),
      formFactor: proc.formFactor,
      persistPagedCache: proc.persistPagedCache,
      coldCapture: proc.coldCapture === null ? null : { blocks: proc.coldCapture.blocks, ms: proc.coldCapture.ms },
      health: proc.health,
      mem: {
        active: proc.mem.active,
        peak: proc.mem.peak,
        cache: proc.mem.cache,
        ...(proc.mem.kvPool !== undefined ? { kvPool: proc.mem.kvPool } : {}),
        wiredLimit: proc.mem.wiredLimit,
        rss: proc.mem.rss,
        ...(proc.mem.physFootprint !== undefined ? { physFootprint: proc.mem.physFootprint } : {}),
        ...(proc.mem.peakPhysFootprint !== undefined ? { peakPhysFootprint: proc.mem.peakPhysFootprint } : {}),
        ...(proc.mem.swapUsed !== undefined ? { swapUsed: proc.mem.swapUsed } : {}),
        ...(proc.mem.swapTotal !== undefined ? { swapTotal: proc.mem.swapTotal } : {}),
        ...(proc.mem.diskReadBytes !== undefined ? { diskReadBytes: proc.mem.diskReadBytes } : {}),
        ...(proc.mem.memorystatusLevel !== undefined ? { memorystatusLevel: proc.mem.memorystatusLevel } : {}),
        ...(proc.mem.freeVramBytes !== undefined ? { freeVramBytes: proc.mem.freeVramBytes } : {}),
      },
      governor:
        proc.governor === null
          ? null
          : {
              pressure: proc.governor.pressure,
              hostPressure: proc.governor.hostPressure,
              growthAllowed: proc.governor.growthAllowed,
              hostSpareBytes: proc.governor.hostSpareBytes,
              hostSpareReserveBytes: proc.governor.hostSpareReserveBytes,
              hostHeadroomBytes: proc.governor.hostHeadroomBytes,
              publicationsRefused: proc.governor.publicationsRefused,
              diskStatePublications: proc.governor.diskStatePublications,
              deniedReservations: proc.governor.deniedReservations,
              metalOutOfMemory: proc.governor.metalOutOfMemory,
            },
      work: {
        ms: {
          loading: proc.work.ms.loading,
          waiting: proc.work.ms.waiting,
          prepare: proc.work.ms.prepare,
          prefill: proc.work.ms.prefill,
          decode: proc.work.ms.decode,
          running: proc.work.ms.running,
        },
      },
      loading: proc.loading.map((l) => ({
        model: l.model,
        startedAt: l.startedAt,
        phase: l.phase,
        stepsDone: l.stepsDone,
        steps: l.steps,
      })),
      ...(proc.unhealthyModels !== undefined && proc.unhealthyModels.length > 0
        ? {
            unhealthyModels: proc.unhealthyModels.map((u) => ({
              name: u.name,
              reason: freeLine(u.reason, scrub),
            })),
          }
        : {}),
      ...(proc.lastLoad !== undefined
        ? {
            lastLoad: {
              label: proc.lastLoad.label,
              startedAt: proc.lastLoad.startedAt,
              ...(proc.lastLoad.finishedAt !== undefined ? { finishedAt: proc.lastLoad.finishedAt } : {}),
              ...(proc.lastLoad.ok !== undefined ? { ok: proc.lastLoad.ok } : {}),
              ...(proc.lastLoad.error !== undefined ? { error: freeLine(proc.lastLoad.error, scrub) } : {}),
            },
          }
        : {}),
      rates: {
        windowMs: proc.rates.windowMs,
        outputTps: proc.rates.outputTps,
        prefillTps: proc.rates.prefillTps,
      },
      counters: {
        ok: proc.counters.ok,
        error: proc.counters.error,
        cancelled: proc.counters.cancelled,
        outputTokens: proc.counters.outputTokens,
        loads: proc.counters.loads,
        rejected: proc.counters.rejected,
      },
      models: proc.models.map((m) => ({
        name: m.name,
        modelType: m.modelType,
        ctxWindow: m.ctxWindow,
        paged: m.paged,
        maxConcurrent: m.maxConcurrent,
        loadedAt: m.loadedAt,
        loadMs: m.loadMs,
        inFlight: m.inFlight,
        queued: m.queued,
        queueLimit: m.queueLimit,
        pool:
          m.pool === null
            ? null
            : {
                at: m.pool.at,
                blockCapacity: m.pool.blockCapacity,
                allocatedBlocks: m.pool.allocatedBlocks,
                freeBlocks: m.pool.freeBlocks,
                reclaimableBlocks: m.pool.reclaimableBlocks,
              },
        experts:
          m.experts === null
            ? null
            : {
                inMemory: m.experts.inMemory,
                total: m.experts.total,
                streaming: m.experts.streaming,
              },
        images: m.images,
      })),
    })),
  };
}

export async function exportHostInput(deps: ExportHostDeps): Promise<ExportHostInput> {
  const [keys, state, live, diskFreeBytes, gpu, nativeErrorLog] = await Promise.all([
    exportKeys(deps),
    deps.chatState().catch(() => null),
    deps.live().catch(() => null),
    deps.diskFreeBytes === undefined ? Promise.resolve(undefined) : deps.diskFreeBytes().catch(() => null),
    deps.gpu === undefined ? Promise.resolve(undefined) : deps.gpu().catch(() => null),
    deps.nativeErrorFile === undefined
      ? Promise.resolve(null)
      : Promise.resolve()
          .then(() => deps.nativeErrorFile!())
          .then((p) => readNativeErrorTail(p))
          .catch(() => null),
  ]);
  const machine = machineFacts();
  const scrub = scrubOf(deps.names, keys.needles);
  return {
    needles: keys.needles,
    keysComplete: keys.complete,
    engine: live === null ? null : engineFacts(live, scrub, (deps.now ?? Date.now)()),
    ...(nativeErrorLog !== null ? { nativeErrorLog } : {}),
    names: deps.names,
    setup: {
      portato: deps.version,
      platform: machine.platform,
      release: machine.release,
      arch: machine.arch,
      chip: machine.chip,
      memoryBytes: machine.memoryBytes,
      ...(diskFreeBytes !== undefined ? { diskFreeBytes } : {}),
      ...(gpu !== undefined ? { gpu } : {}),
      agent: state?.agent.tag ?? null,
      ...(deps.browser === undefined ? {} : { browser: deps.browser() }),
      models: (state?.models ?? []).map((m) => ({
        id: m.id,
        format: m.format,
        variant: m.variant,
        family: m.family,
        contextTokens: m.contextTokens,
      })),
    },
  };
}
