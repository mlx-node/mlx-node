/**
 * Runtime time series of the inference process, appended as JSON Lines to
 * `$HOME/.mlx-node/metrics/runtime/<YYYY-MM-DD>-<pid>.jsonl`, plus the record
 * types of the `live-<pid>.json` heartbeat. Read by the Control Panel ingest
 * (`packages/dashboard/src/ingest/runtime.ts`) and live watcher.
 *
 * Every field is a number, a closed enum or an identifier. The sink is fully
 * async and never throws: telemetry must never stall or break inference.
 */

import { appendFile, mkdir, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { resolveMlxNodeHome } from './host/paths.js';
import { metricsEnvDisabled, type ExpertResidency } from './metrics-trace.js';
import type { WorkMs } from './work-ledger.js';

export type { WorkMs };

export type HostKind = 'serve' | 'launch' | 'desktop' | 'embedded';
export const HOST_KINDS: readonly HostKind[] = ['serve', 'launch', 'desktop', 'embedded'];

export type RuntimeHealth = 'ok' | 'loading' | 'degraded' | 'error';
export type HostFormFactor = 'laptop' | 'desktop';
export type RuntimeCapability = 'chat' | 'audio' | 'rerank' | 'decision';

/** Per file; beyond it only `load` and `exit` records are appended. */
export const RUNTIME_FILE_MAX_BYTES = 16 * 1024 * 1024;
/** Pending appends; the oldest `sample` is dropped first. */
export const SINK_QUEUE_MAX = 256;
/** Days a runtime series file is kept. */
export const RUNTIME_RETENTION_DAYS = 14;
/** One record is one line shorter than this. */
const LINE_MAX_BYTES = 4096;
/** `close()` waits at most this long for the queue to drain. */
const CLOSE_DRAIN_MS = 1000;

/** Directory holding `<YYYY-MM-DD>-<pid>.jsonl` series and `live-<pid>.json` heartbeats. */
export function metricsRuntimeDir(): string {
  return join(resolveMlxNodeHome(), 'metrics', 'runtime');
}

interface RuntimeBase {
  v: 1;
  ts: number;
  pid: number;
  /** Process start (ms since epoch). `${startedAt}-${pid}` is the process key. */
  startedAt: number;
}

/** First line of every file. */
export interface RuntimeProcRecord extends RuntimeBase {
  k: 'proc';
  host: HostKind;
  /** `@mlx-node/server` package version. */
  version: string;
  port: number;
  wiredLimitBytes: number;
  totalMemBytes: number;
  /** `os.cpus()[0].model`, e.g. `Apple M5 Max`. */
  chip: string;
}

export interface RuntimeSampleRecord extends RuntimeBase {
  k: 'sample';
  /** Milliseconds since this process's previous sample (0 for the first). */
  dtMs: number;
  /** Busy state at the moment of the sample. */
  busy: boolean;
  /** Milliseconds the process was busy since its previous sample, measured from busy edges. */
  busyMs: number;
  health: RuntimeHealth;
  memActive: number;
  memPeak: number;
  memCache: number;
  /** `process.memoryUsage.rss()`. */
  rss: number;
  /** Darwin `ri_phys_footprint` in bytes; absent off macOS or when unavailable. */
  physFootprint?: number;
  /** Darwin `ri_lifetime_max_phys_footprint` in bytes; absent off macOS or when unavailable. */
  peakPhysFootprint?: number;
  /** Host `vm.swapusage` used bytes; absent off macOS or when unavailable. */
  swapUsed?: number;
  /** Turns in native flight, all models. */
  inFlight: number;
  /** Requests parked in admission lanes, all models. */
  queued: number;
  /** Distinct resident model objects. */
  resident: number;
  dOk: number;
  dError: number;
  dCancelled: number;
  dOutTokens: number;
  /** Requests answered with HTTP 429 since the previous sample. */
  dRejected: number;
  /** Records the sink dropped since the previous sample. Omitted when 0. */
  dropped?: number;
  /** GPU pipelines created while serving since the process started (cumulative); absent while the counter is off. */
  pipelinesCreatedWhileServing?: number;
  /** Lane-ms per state since the previous sample (`work.ms` of the live file); `loadingMs` is wall ms. */
  loadingMs?: number;
  waitingMs?: number;
  prepareMs?: number;
  prefillMs?: number;
  decodeMs?: number;
  runningMs?: number;
  /** Output tokens after each lane's first, and the ms with at least one lane decoding, since the previous sample. */
  rateOutTokens?: number;
  rateOutMs?: number;
  /** Rated prefill tokens (256+ token prefills) and their lane prefill ms, since the previous sample. */
  ratePrefillTokens?: number;
  ratePrefillMs?: number;
}

/** One idle snapshot of a model's scheduler. Counters are cumulative for the model's lifetime. */
export interface RuntimeSchedRecord extends RuntimeBase {
  k: 'sched';
  model: string;
  /** Turns sent to this model object since its load, read when the stats call was sent. All lanes, not only scheduled. */
  turns: number;
  blockCapacity: number;
  allocatedBlocks: number;
  freeBlocks: number;
  reclaimableBlocks: number;
  watermarkBlocks: number;
  reservedBlocks: number;
  memoryCapacityBytes: number;
  memoryWatermarkBytes: number;
  reservedBlockBytes: number;
  reservedStateBytes: number;
  globalSteps: number;
  admitted: number;
  completed: number;
  maxBatchOccupancy: number;
  fusedGreedyEpilogueSteps: number;
  admissionDeferredBlocks: number;
  admissionDeferredState: number;
  rowsAllocEvicted: number;
  preemptions: number;
  preemptionsRecompute: number;
  preemptionsSsd: number;
  ssdRestoreWaiting: number;
  ssdRestoreBytes: number;
  ssdRestoreWaitMs: number;
  /** `[occupancy, steps]` pairs. */
  occHist: Array<[number, number]>;
}

export interface RuntimeLoadRecord extends RuntimeBase {
  k: 'load';
  model: string;
  modelType: string;
  capability: RuntimeCapability;
  ms: number;
  ok: boolean;
  /** The load-time warm-up, when the load ran one. */
  warmupMs?: number;
  warmupSteps?: number;
  warmupSkipped?: number;
  warmupReset?: number;
  warmupPipelines?: number;
  warmupCompileMs?: number;
  warmupPeakBytes?: number;
  /**
   * Where the routed experts live after the load, the slots per layer (the expert count on a direct store) and
   * the checkpoint's experts per layer; models with `residencyInfo()` only.
   */
  residency?: ExpertResidency;
  expertSlots?: number;
  expertCount?: number;
  /** The bank bytes the host gate admits beside what stays anonymous, read when residency was chosen. */
  bankBudgetBytes?: number;
  /** Wired + compressor + anonymous − purgeable at that read, and its four parts. */
  liveNonReclaimableBytes?: number;
  hostWiredBytes?: number;
  hostCompressorBytes?: number;
  hostAnonymousBytes?: number;
  hostPurgeableBytes?: number;
  /** What the plan holds beside the experts. */
  anonymousNeedBytes?: number;
  /** This process's MLX active plus cache bytes when residency was chosen. */
  selfMlxBytes?: number;
}

/** Clean shutdown only. A killed process leaves none. */
export interface RuntimeExitRecord extends RuntimeBase {
  k: 'exit';
  uptimeMs: number;
}

export type RuntimeTraceRecord =
  | RuntimeProcRecord
  | RuntimeSampleRecord
  | RuntimeSchedRecord
  | RuntimeLoadRecord
  | RuntimeExitRecord;

export interface RuntimeLiveModel {
  name: string;
  modelType: string;
  ctxWindow: number;
  paged: boolean;
  maxConcurrent: number;
  loadedAt: number | null;
  loadMs: number | null;
  inFlight: number;
  queued: number;
  queueLimit: number | null;
  /** Live atomic pool snapshot when available, else last idle scheduler snapshot; null without a pool. */
  pool: {
    at: number;
    blockCapacity: number;
    allocatedBlocks: number;
    freeBlocks: number;
    reclaimableBlocks: number;
  } | null;
  /** The directory name of the model's open persistent state cache under its cache root; null without one. */
  stateNamespace: string | null;
  /**
   * Routed experts per layer held in memory, the checkpoint's experts per layer, and whether the others stream
   * from the SSD; null for a model without `residencyInfo()`.
   */
  experts: { inMemory: number; total: number; streaming: boolean } | null;
  /** The loaded model's `supportsImages()` is true; false without the method; null when the call threw. */
  images: boolean | null;
}

export type RuntimeSlotReason = 'exclusive' | 'coalesce' | 'prefill_order' | 'memory' | 'lane';

export interface RuntimeLiveTurn {
  traceId: string;
  model: string;
  modelId: string | null;
  ctxWindow: number | null;
  startedAt: number;
  stream: boolean;
  dispatch: 'start' | 'continue' | 'continue_tool';
  phase: 'queued' | 'slot' | 'prepare' | 'prefill' | 'decode' | null;
  /** Creation → pickup by the model thread, rounded to ms; null when native does not report it. */
  waitMs: number | null;
  /** Time the scheduler could not start the turn, rounded to ms; null before pickup or when not reported. */
  slotMs: number | null;
  /** Wire-compatible slot reason (`'exclusive'` or null); older remote desktops reject other strings. */
  slotReason: 'exclusive' | null;
  /** Granular slot wait reason while in `slot`; omitted outside `slot` or when unspecified. */
  slotDetail?: RuntimeSlotReason | null;
  /** Time spent preparing the prompt before its prefill, rounded to ms; null before pickup or when not reported. */
  prepareMs: number | null;
  /** Prefill start to the first token (or to now), rounded to ms; null before the prefill. */
  prefillElapsedMs: number | null;
  /** Time since the first token, rounded to ms; null before it. */
  decodeElapsedMs: number | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  prefillTotal: number | null;
  prefillDone: number | null;
  generatedTokens: number | null;
  /** The session the client named on the request (`x-grok-session-id`); null when it named none. */
  clientSession: string | null;
}

/** One model load in flight. `stepsDone` / `steps` are null when native reports no progress for it. */
export interface RuntimeLiveLoad {
  model: string;
  startedAt: number;
  phase: 'weights' | 'kernels';
  stepsDone: number | null;
  steps: number | null;
}

export type RuntimeGovernorPressure = 'normal' | 'warning' | 'critical';

/** Memory governor pressure and publication counters from the last health poll. */
export interface RuntimeLiveGovernor {
  pressure: RuntimeGovernorPressure;
  hostPressure: RuntimeGovernorPressure;
  growthAllowed: boolean;
  hostSpareBytes: number | null;
  hostSpareReserveBytes: number;
  hostHeadroomBytes: number | null;
  publicationsRefused: number;
  diskStatePublications: number;
  deniedReservations: number;
  metalOutOfMemory: number;
}

/** `live-<pid>.json`: replaced atomically (tmp + rename). */
export interface RuntimeLiveFile {
  v: 3;
  pid: number;
  startedAt: number;
  ts: number;
  /** The writer promises the next write within this many ms. */
  intervalMs: number;
  host: HostKind;
  version: string;
  port: number;
  /** This machine: a Mac with an internal battery is a laptop, any other Mac a desktop; null off macOS. */
  formFactor: HostFormFactor | null;
  /** Whether this engine's model loads see the paged KV disk cache switched on. */
  persistPagedCache: boolean;
  /** The per-turn capture limits the paged loads read; null when the disk cache is off. */
  coldCapture: { blocks: number; ms: number } | null;
  /** The stored states' cache folder (`--cache-dir`, null for the default) and one open tier's limit, else null. */
  stateCache: { dir: string | null; limitBytes: number | null };
  health: RuntimeHealth;
  mem: {
    active: number;
    peak: number;
    cache: number;
    wiredLimit: number;
    rss: number;
    physFootprint?: number;
    peakPhysFootprint?: number;
    swapUsed?: number;
  };
  /** Memory governor pressure and publication counters from the last health poll; null while inactive. */
  governor: RuntimeLiveGovernor | null;
  /** Lane-ms per state since the process started, rounded; `loading` is wall ms with a load in flight. */
  work: { ms: WorkMs };
  /**
   * Over the last `windowMs`: output tokens per second while at least one lane decodes (all lanes, each lane's first
   * token left out), and prefill tokens per second of lane prefill time (prefills of 256+ tokens, cached prefix not
   * counted). Null when the window holds no such time.
   */
  rates: { windowMs: number; outputTps: number | null; prefillTps: number | null };
  /** Loads in flight, oldest first; empty when idle. */
  loading: RuntimeLiveLoad[];
  counters: { ok: number; error: number; cancelled: number; outputTokens: number; loads: number; rejected: number };
  models: RuntimeLiveModel[];
  /** At most 32, oldest first. */
  turns: RuntimeLiveTurn[];
}

export interface RuntimeTraceOptions {
  dir?: string;
  /** The `proc` record each new day file starts with, stamped with the write time. */
  proc: Omit<RuntimeProcRecord, 'ts'>;
}

/** UTC day of an epoch-ms instant, `YYYY-MM-DD`. */
function utcDay(ts: number): string {
  return new Date(ts).toISOString().slice(0, 10);
}

/**
 * Async append-only sink: one `appendFile` in flight, FIFO queue capped at
 * {@link SINK_QUEUE_MAX}, day rotation by the record's UTC date, never throws.
 */
export class RuntimeTrace {
  readonly enabled: boolean;
  private readonly dir: string;
  private readonly proc: Omit<RuntimeProcRecord, 'ts'>;
  private readonly queue: RuntimeTraceRecord[] = [];
  private draining: Promise<void> | null = null;
  private dropped = 0;
  private closed = false;
  private file: string | null = null;
  private fileBytes = 0;
  private headerFile: string | null = null;
  private dirReady = false;
  /** The open file may end in a torn line: the next append starts with a line break. */
  private lead = false;

  constructor(opts: RuntimeTraceOptions) {
    this.enabled = !metricsEnvDisabled();
    this.dir = opts.dir ?? metricsRuntimeDir();
    this.proc = opts.proc;
  }

  fileFor(ts: number): string {
    return join(this.dir, `${utcDay(ts)}-${this.proc.pid}.jsonl`);
  }

  /** Queue one record. Never blocks, never throws. */
  append(rec: RuntimeTraceRecord): void {
    if (!this.enabled || this.closed) return;
    this.queue.push(rec);
    if (this.queue.length > SINK_QUEUE_MAX) {
      let victim = -1;
      for (let i = 0; i < this.queue.length; i++) {
        if (this.queue[i]!.k === 'sample') {
          victim = i;
          break;
        }
      }
      this.queue.splice(victim === -1 ? 0 : victim, 1);
      this.dropped += 1;
    }
    this.draining ??= this.drain();
  }

  /** Records dropped since the last call; resets the count. */
  takeDropped(): number {
    const count = this.dropped;
    this.dropped = 0;
    return count;
  }

  /** Drain the queue (at most {@link CLOSE_DRAIN_MS}), then accept nothing more. */
  async close(): Promise<void> {
    if (this.closed) return;
    const pending = this.draining;
    if (pending !== null) {
      let timer: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([
        pending,
        new Promise<void>((resolve) => {
          timer = setTimeout(resolve, CLOSE_DRAIN_MS);
        }),
      ]);
      if (timer !== undefined) clearTimeout(timer);
    }
    this.closed = true;
    this.queue.length = 0;
  }

  private async drain(): Promise<void> {
    try {
      while (this.queue.length > 0) {
        const rec = this.queue.shift()!;
        try {
          await this.write(rec);
        } catch {
          // A failed append is lost; the next one re-creates the directory and re-stats the file.
          this.dirReady = false;
          this.file = null;
        }
      }
    } finally {
      this.draining = null;
    }
  }

  private async write(rec: RuntimeTraceRecord): Promise<void> {
    const file = this.fileFor(rec.ts);
    if (file !== this.file) {
      if (!this.dirReady) {
        await mkdir(this.dir, { recursive: true });
        this.dirReady = true;
      }
      this.file = file;
      this.fileBytes = await stat(file).then(
        (s) => s.size,
        () => 0,
      );
      this.lead = this.fileBytes > 0;
    }
    if (this.fileBytes >= RUNTIME_FILE_MAX_BYTES && rec.k !== 'load' && rec.k !== 'exit') return;
    if (this.headerFile !== file && rec.k !== 'proc') {
      // An earlier process with the same pid may own this day file: every sink writes its own header.
      this.headerFile = file;
      try {
        await this.appendLine(file, { ...this.proc, ts: rec.ts });
      } catch (err) {
        this.headerFile = null;
        throw err;
      }
    }
    await this.appendLine(file, rec);
    if (rec.k === 'proc') this.headerFile = file;
  }

  private async appendLine(file: string, rec: RuntimeTraceRecord): Promise<void> {
    const json = `${JSON.stringify(rec)}\n`;
    if (Buffer.byteLength(json) >= LINE_MAX_BYTES) return;
    if (!this.dirReady) {
      await mkdir(this.dir, { recursive: true });
      this.dirReady = true;
    }
    const line = this.lead ? `\n${json}` : json;
    await appendFile(file, line);
    this.lead = false;
    this.fileBytes += Buffer.byteLength(line);
  }
}
