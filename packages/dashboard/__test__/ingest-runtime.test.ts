import {
  appendFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import {
  ALLOWLISTED_PERF_ENV_FLAGS,
  collectAllowlistedEnvFlags,
  RuntimeTrace,
  type RuntimeGovernorRecord,
  type RuntimeLoadRecord,
  type RuntimeProcRecord,
  type RuntimeSampleRecord,
  type RuntimeSchedRecord,
} from '../../server/src/runtime-trace.js';
import { openDashboardDb, type DashboardDb } from '../src/db/open.js';
import {
  runtimeFiles,
  runtimeGov,
  runtimeLoads,
  runtimeProcs,
  runtimeSamples,
  runtimeSched,
} from '../src/db/schema.js';
import {
  ALLOWLISTED_PERF_ENV_SCHEMA,
  envFlagsJsonOrNull,
  ingestRuntime,
  parseEnvFlags,
  pickEnvFlags,
} from '../src/ingest/runtime.js';

const DAY_MS = 86_400_000;
const T0 = Date.UTC(2026, 10, 10, 9, 0, 0);
const PID = 31337;
const STARTED = T0 - 1000;

const PROC: Omit<RuntimeProcRecord, 'ts'> = {
  v: 1,
  k: 'proc',
  pid: PID,
  startedAt: STARTED,
  host: 'desktop',
  version: '0.0.21',
  port: 8765,
  wiredLimitBytes: 100_000_000_000,
  totalMemBytes: 128_000_000_000,
  chip: 'Apple M5 Max',
};

function sample(ts: number, extra: Partial<RuntimeSampleRecord> = {}): RuntimeSampleRecord {
  return {
    v: 1,
    k: 'sample',
    ts,
    pid: PID,
    startedAt: STARTED,
    dtMs: 5000,
    busy: true,
    busyMs: 4000,
    health: 'ok',
    memActive: 10,
    memPeak: 20,
    memCache: 5,
    rss: 300,
    inFlight: 2,
    queued: 1,
    resident: 1,
    dOk: 3,
    dError: 1,
    dCancelled: 0,
    dOutTokens: 400,
    dRejected: 2,
    ...extra,
  };
}

/** Ten distinct values, so a field bound to the wrong column shows. */
const WORK = {
  loadingMs: 11,
  waitingMs: 22,
  prepareMs: 33,
  prefillMs: 44,
  decodeMs: 55,
  runningMs: 66,
  rateOutTokens: 77,
  rateOutMs: 88,
  ratePrefillTokens: 99,
  ratePrefillMs: 110,
} satisfies Partial<RuntimeSampleRecord>;

const WORK_FIELDS = Object.keys(WORK) as Array<keyof typeof WORK>;

function sched(ts: number): RuntimeSchedRecord {
  return {
    v: 1,
    k: 'sched',
    ts,
    pid: PID,
    startedAt: STARTED,
    model: 'Qwen3.6-35B-A3B-4bit',
    turns: 9,
    blockCapacity: 1000,
    allocatedBlocks: 10,
    freeBlocks: 900,
    reclaimableBlocks: 90,
    watermarkBlocks: 20,
    reservedBlocks: 5,
    memoryCapacityBytes: 8_000_000_000,
    memoryWatermarkBytes: 160_000_000,
    reservedBlockBytes: 40_000_000,
    reservedStateBytes: 1_000_000,
    globalSteps: 500,
    admitted: 7,
    completed: 7,
    maxBatchOccupancy: 3,
    fusedGreedyEpilogueSteps: 0,
    admissionDeferredBlocks: 1,
    admissionDeferredState: 0,
    rowsAllocEvicted: 0,
    preemptions: 2,
    preemptionsRecompute: 1,
    preemptionsSsd: 1,
    ssdRestoreWaiting: 0,
    ssdRestoreBytes: 4096,
    ssdRestoreWaitMs: 12.5,
    occHist: [
      [1, 300],
      [2, 200],
    ],
  };
}

/** The real inference-side sink, so the reader is pinned to the writer's bytes. The suite env turns metrics off. */
function sinkAt(dir: string): RuntimeTrace {
  const saved = process.env.MLX_AGENT_METRICS;
  process.env.MLX_AGENT_METRICS = '1';
  try {
    return new RuntimeTrace({ dir, proc: PROC });
  } finally {
    if (saved === undefined) delete process.env.MLX_AGENT_METRICS;
    else process.env.MLX_AGENT_METRICS = saved;
  }
}

async function writeSeries(dir: string): Promise<void> {
  const sink = sinkAt(dir);
  sink.append(sample(T0));
  sink.append(sched(T0 + 1000));
  sink.append({
    v: 1,
    k: 'load',
    ts: T0 + 2000,
    pid: PID,
    startedAt: STARTED,
    model: 'Qwen3.6-35B-A3B-4bit',
    modelType: 'qwen3_5_moe',
    capability: 'chat',
    ms: 4321.5,
    ok: true,
  });
  sink.append(sample(T0 + 5000, { busy: false, busyMs: 1200 }));
  sink.append({ v: 1, k: 'exit', ts: T0 + 9000, pid: PID, startedAt: STARTED, uptimeMs: 10_000 });
  await sink.close();
}

let dash: DashboardDb;
let base: string;
let dir: string;

beforeEach(() => {
  dash = openDashboardDb(':memory:');
  base = mkdtempSync(join(tmpdir(), 'dash-runtime-'));
  dir = join(base, 'runtime');
});

afterEach(() => {
  dash.close();
  rmSync(base, { recursive: true, force: true });
});

describe('ingestRuntime', () => {
  it('ingests proc, sample, sched, load and exit records', async () => {
    await writeSeries(dir);
    const res = await ingestRuntime(dash, dir);
    expect(res).toMatchObject({ files: 1, records: 6, pruned: 0, warnings: [] });

    const procs = dash.db.select().from(runtimeProcs).all();
    expect(procs).toEqual([
      {
        procKey: `${STARTED}-${PID}`,
        pid: PID,
        startedAt: STARTED,
        host: 'desktop',
        version: '0.0.21',
        port: 8765,
        chip: 'Apple M5 Max',
        wiredLimitBytes: 100_000_000_000,
        totalMemBytes: 128_000_000_000,
        backend: null,
        gpuName: null,
        gpuCoreCount: null,
        appleGpuGen: null,
        metalNax: null,
        cudaSmMajor: null,
        cudaSmMinor: null,
        isUnifiedMemory: null,
        mlxVersion: null,
        gitSha: null,
        envFlagsJson: null,
        firstTs: T0,
        lastTs: T0 + 9000,
        exitTs: T0 + 9000,
        uptimeMs: 10_000,
      },
    ]);
    const samples = dash.db.select().from(runtimeSamples).all();
    expect(samples).toHaveLength(2);
    expect(samples[0]).toMatchObject({
      ts: T0,
      dtMs: 5000,
      busy: 1,
      busyMs: 4000,
      health: 'ok',
      memActive: 10,
      memPeak: 20,
      memCache: 5,
      rss: 300,
      inFlight: 2,
      queued: 1,
      resident: 1,
      dOk: 3,
      dError: 1,
      dCancelled: 0,
      dOutTokens: 400,
      dRejected: 2,
    });
    expect(samples[1]).toMatchObject({ busy: 0, busyMs: 1200 });
    const snaps = dash.db.select().from(runtimeSched).all();
    expect(snaps).toHaveLength(1);
    expect(snaps[0]).toMatchObject({
      model: 'Qwen3.6-35B-A3B-4bit',
      blockCapacity: 1000,
      maxBatchOccupancy: 3,
      preemptionsSsd: 1,
      ssdRestoreWaitMs: 12.5,
      turns: 9,
      occHist: '[[1,300],[2,200]]',
    });
    const loads = dash.db.select().from(runtimeLoads).all();
    expect(loads).toHaveLength(1);
    expect(loads[0]).toMatchObject({ model: 'Qwen3.6-35B-A3B-4bit', capability: 'chat', ms: 4321.5, ok: 1 });

    const again = await ingestRuntime(dash, dir);
    expect(again.files).toBe(0);
    expect(dash.db.select().from(runtimeSamples).all()).toHaveLength(2);
  });

  it('stores each work delta of a sample in its own column', async () => {
    const sink = sinkAt(dir);
    sink.append(sample(T0, WORK));
    await sink.close();
    await ingestRuntime(dash, dir);
    const rows = dash.db.select().from(runtimeSamples).all();
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject(WORK);
  });

  it('stores NULL work columns for a sample written before the work deltas', async () => {
    await writeSeries(dir);
    await ingestRuntime(dash, dir);
    const rows = dash.db.select().from(runtimeSamples).all();
    expect(rows).toHaveLength(2);
    for (const row of rows) {
      expect(Object.fromEntries(WORK_FIELDS.map((field) => [field, row[field]]))).toEqual(
        Object.fromEntries(WORK_FIELDS.map((field) => [field, null])),
      );
    }
  });

  it('stores no turn count for a scheduler snapshot of an engine that did not write one', async () => {
    const sink = sinkAt(dir);
    const old: Partial<RuntimeSchedRecord> = sched(T0 + 1000);
    delete old.turns;
    sink.append(old as RuntimeSchedRecord);
    await sink.close();
    await ingestRuntime(dash, dir);
    expect(
      dash.db
        .select()
        .from(runtimeSched)
        .all()
        .map((row) => row.turns),
    ).toEqual([null]);
  });

  it('appends only new records on the next pass', async () => {
    await writeSeries(dir);
    await ingestRuntime(dash, dir);
    const sink = sinkAt(dir);
    sink.append(sample(T0 + 20_000));
    await sink.close();
    const later = Date.now() / 1000 + 5;
    const [name] = readdirSync(dir);
    utimesSync(join(dir, name), later, later);

    const res = await ingestRuntime(dash, dir);
    // A new sink writes its own proc header before the sample.
    expect(res.records).toBe(2);
    expect(dash.db.select().from(runtimeSamples).all()).toHaveLength(3);
    expect(dash.db.select().from(runtimeProcs).all()).toHaveLength(1);
    expect(dash.db.select().from(runtimeProcs).all()[0].lastTs).toBe(T0 + 20_000);
  });

  it('prunes files older than 14 days', async () => {
    await writeSeries(dir);
    const [name] = readdirSync(dir);
    const file = join(dir, name);
    const old = (Date.now() - 15 * DAY_MS) / 1000;
    utimesSync(file, old, old);

    const res = await ingestRuntime(dash, dir);
    expect(res.pruned).toBe(1);
    expect(existsSync(file)).toBe(false);
    expect(dash.db.select().from(runtimeSamples).all()).toHaveLength(0);
    expect(dash.db.select().from(runtimeFiles).all()).toHaveLength(0);
  });

  it('removes process rows with no remaining data', async () => {
    await writeSeries(dir);
    await ingestRuntime(dash, dir);
    expect(dash.db.select().from(runtimeProcs).all()).toHaveLength(1);

    for (const name of readdirSync(dir)) rmSync(join(dir, name));
    await ingestRuntime(dash, dir);
    expect(dash.db.select().from(runtimeProcs).all()).toHaveLength(0);
    expect(dash.db.select().from(runtimeSched).all()).toHaveLength(0);
    expect(dash.db.select().from(runtimeLoads).all()).toHaveLength(0);
    expect(dash.db.select().from(runtimeFiles).all()).toHaveLength(0);
  });

  it('keeps a process row whose first pass read only the proc header', async () => {
    mkdirSync(dir, { recursive: true });
    const file = join(dir, `2026-11-10-${PID}.jsonl`);
    writeFileSync(file, `${JSON.stringify({ ...PROC, ts: T0 })}\n`);
    expect((await ingestRuntime(dash, dir)).records).toBe(1);

    appendFileSync(file, `${JSON.stringify(sample(T0 + 5000))}\n`);
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);
    expect((await ingestRuntime(dash, dir)).records).toBe(1);

    const procs = dash.db.select().from(runtimeProcs).all();
    expect(procs).toHaveLength(1);
    expect(procs[0]).toMatchObject({
      host: 'desktop',
      version: '0.0.21',
      port: 8765,
      chip: 'Apple M5 Max',
      wiredLimitBytes: 100_000_000_000,
      totalMemBytes: 128_000_000_000,
      firstTs: T0,
      lastTs: T0 + 5000,
    });
  });

  it('keeps a process row whose rewritten file now holds only its proc header', async () => {
    await writeSeries(dir);
    await ingestRuntime(dash, dir);
    const [name] = readdirSync(dir);
    const file = join(dir, name);
    writeFileSync(file, `${JSON.stringify({ ...PROC, ts: T0 + 20_000 })}\n`);
    const later = Date.now() / 1000 + 5;
    utimesSync(file, later, later);

    expect((await ingestRuntime(dash, dir)).records).toBe(1);
    expect(dash.db.select().from(runtimeSamples).all()).toHaveLength(0);
    const procs = dash.db.select().from(runtimeProcs).all();
    expect(procs).toHaveLength(1);
    expect(procs[0]).toMatchObject({ host: 'desktop', version: '0.0.21', port: 8765, chip: 'Apple M5 Max' });
  });

  it('skips live files and tmp files', async () => {
    mkdirSync(dir, { recursive: true });
    const line = `${JSON.stringify(sample(T0))}\n`;
    writeFileSync(join(dir, `live-${PID}.json`), line);
    writeFileSync(join(dir, `live-${PID}.json.tmp`), line);
    writeFileSync(join(dir, '2026-11-10-1.jsonl.tmp'), line);

    const res = await ingestRuntime(dash, dir);
    expect(res.files).toBe(0);
    expect(dash.db.select().from(runtimeSamples).all()).toHaveLength(0);
    expect(dash.db.select().from(runtimeFiles).all()).toHaveLength(0);
  });

  it('symlinked root skips the pass', async () => {
    const real = join(base, 'elsewhere');
    await writeSeries(real);
    const [name] = readdirSync(real);
    const old = (Date.now() - 30 * DAY_MS) / 1000;
    utimesSync(join(real, name), old, old);
    symlinkSync(real, dir);

    const res = await ingestRuntime(dash, dir);
    expect(res).toEqual({ files: 0, records: 0, pruned: 0, warnings: [] });
    expect(existsSync(join(real, name))).toBe(true);
  });

  it('clears every runtime table when the directory is gone', async () => {
    await writeSeries(dir);
    await ingestRuntime(dash, dir);
    rmSync(dir, { recursive: true });
    await ingestRuntime(dash, dir);
    expect(dash.db.select().from(runtimeProcs).all()).toHaveLength(0);
    expect(dash.db.select().from(runtimeSamples).all()).toHaveLength(0);
    expect(dash.db.select().from(runtimeFiles).all()).toHaveLength(0);
  });

  it('ingests load residency, host-gate, and warmup fields and rejects invalid values', async () => {
    const loadFields = {
      residency: 'host-gate' as const,
      expertSlots: 96,
      expertCount: 256,
      bankBudgetBytes: 14_000_000_000,
      liveNonReclaimableBytes: 18_500_000_000,
      hostWiredBytes: 9_100_000_000,
      hostCompressorBytes: 2_300_000_000,
      hostAnonymousBytes: 8_400_000_000,
      hostPurgeableBytes: 1_300_000_000,
      anonymousNeedBytes: 6_200_000_000,
      selfMlxBytes: 4_500_000_000,
      warmupMs: 2345.5,
      warmupSteps: 6,
      warmupSkipped: 2,
      warmupReset: 1,
      warmupPipelines: 48,
      warmupCompileMs: 1890.25,
      warmupPeakBytes: 24_000_000_000,
    } satisfies Partial<RuntimeLoadRecord>;

    const sink = sinkAt(dir);
    sink.append({
      v: 1,
      k: 'load',
      ts: T0 + 1000,
      pid: PID,
      startedAt: STARTED,
      model: 'Qwen4-35B-A3B-4bit',
      modelType: 'qwen4_exp',
      capability: 'chat',
      ms: 5432.5,
      ok: true,
      ...loadFields,
    });
    sink.append({
      v: 1,
      k: 'load',
      ts: T0 + 2000,
      pid: PID,
      startedAt: STARTED,
      model: 'plain-dense',
      modelType: 'qwen3_5',
      capability: 'chat',
      ms: 800,
      ok: true,
    });
    await sink.close();

    // Append a malformed load line with invalid enum, negative bytes, and non-integer counts.
    const [file] = readdirSync(dir);
    appendFileSync(
      join(dir, file),
      `${JSON.stringify({
        v: 1,
        k: 'load',
        ts: T0 + 3000,
        pid: PID,
        startedAt: STARTED,
        model: 'bad-load',
        modelType: 'qwen4_exp',
        capability: 'chat',
        ms: 100,
        ok: true,
        residency: 'invalid-mode',
        expertSlots: 1.5,
        expertCount: -1,
        bankBudgetBytes: -50,
        hostWiredBytes: 'nope',
        warmupMs: -2,
        warmupSteps: 2.5,
        warmupPeakBytes: -99,
      })}\n`,
    );

    await ingestRuntime(dash, dir);
    const loads = dash.db.select().from(runtimeLoads).all();
    expect(loads).toHaveLength(3);
    expect(loads[0]).toMatchObject({
      model: 'Qwen4-35B-A3B-4bit',
      modelType: 'qwen4_exp',
      capability: 'chat',
      ms: 5432.5,
      ok: 1,
      ...loadFields,
    });
    for (const row of [loads[1], loads[2]]) {
      expect(row).toMatchObject({
        residency: null,
        expertSlots: null,
        expertCount: null,
        bankBudgetBytes: null,
        liveNonReclaimableBytes: null,
        hostWiredBytes: null,
        hostCompressorBytes: null,
        hostAnonymousBytes: null,
        hostPurgeableBytes: null,
        anonymousNeedBytes: null,
        selfMlxBytes: null,
        warmupMs: null,
        warmupSteps: null,
        warmupSkipped: null,
        warmupReset: null,
        warmupPipelines: null,
        warmupCompileMs: null,
        warmupPeakBytes: null,
      });
    }
  });

  it('ingests proc hardware fingerprint, exit uptimeMs, extended sample/sched fields, and large gov records', async () => {
    const hwProc: Omit<RuntimeProcRecord, 'ts'> = {
      ...PROC,
      backend: 'metal',
      gpuName: 'Apple M5 Max',
      gpuCoreCount: 40,
      appleGpuGen: 16,
      metalNax: true,
      cudaSmMajor: 0,
      cudaSmMinor: 0,
      isUnifiedMemory: true,
      mlxVersion: '0.30.1',
    };
    const saved = process.env.MLX_AGENT_METRICS;
    process.env.MLX_AGENT_METRICS = '1';
    let sink: RuntimeTrace;
    try {
      sink = new RuntimeTrace({ dir, proc: hwProc });
    } finally {
      if (saved === undefined) delete process.env.MLX_AGENT_METRICS;
      else process.env.MLX_AGENT_METRICS = saved;
    }

    sink.append(
      sample(T0, {
        physFootprint: 24_000_000_000,
        peakPhysFootprint: 28_000_000_000,
        swapUsed: 512_000_000,
        swapTotal: 4_000_000_000,
        diskReadBytes: 1_024_000_000,
        memorystatusLevel: 62,
        freeVramBytes: 0,
        dropped: 3,
        pipelinesCreatedWhileServing: 19,
      }),
    );
    sink.append({
      ...sched(T0 + 1000),
      prefillTokens: 4096,
      prefillMicros: 125_000,
      replans: 4,
    });

    // Build a large k:'gov' record (~10 KB, well past 4 KB standard LINE_MAX_BYTES, under 16 KB GOV_LINE_MAX_BYTES).
    const decisions = Array.from({ length: 32 }, (_, i) => `decision_${i}: ${'x'.repeat(180)}`);
    const govRec: RuntimeGovernorRecord = {
      v: 1,
      k: 'gov',
      ts: T0 + 2000,
      pid: PID,
      startedAt: STARTED,
      pressure: 'warning',
      hostPressure: 'critical',
      growthAllowed: false,
      limitBytes: 96_000_000_000,
      chargedBytes: 88_000_000_000,
      headroomBytes: 8_000_000_000,
      replans: 5,
      resourceSuspensions: 2,
      resourceResumptions: 1,
      resourceTimeouts: 0,
      capacityExhausted: 1,
      metalOutOfMemory: 0,
      publicationsRefused: 7,
      deniedReservations: 4,
      ttftPartsMs: { ownPrefill: 100.5, claimWait: 12.25, decode: 8.5, otherPrefill: 3.0 },
      decodeGapMs: { p50: 14.5, p99: 88.0, max: 210.5 },
      decodeGapCauses: {
        prefillUnit: { gaps: 2, ms: 40.5 },
        claimWait: { gaps: 1, ms: 15.0 },
        ssdRead: { gaps: 3, ms: 90.0 },
        poolRelease: { gaps: 0, ms: 0 },
        replan: { gaps: 1, ms: 12.5 },
        other: { gaps: 0, ms: 0 },
        prefillMs: 55.25,
      },
      claims: { waiting: 1, bytes: 2_000_000_000, oldestMs: 120.5 },
      resourceWaits: {
        memory: 1,
        concurrency: 0,
        suspended: 1,
        draining: true,
        heldBehindRefusal: 2,
        oldestMs: 450.0,
      },
      accounts: [
        { name: 'kv_pool', current: 32_000_000_000 },
        { name: 'experts', current: 48_000_000_000 },
      ],
      scheduler: [
        {
          model: 'Qwen4-35B-A3B',
          modelId: 1,
          queued: 1,
          waitingResources: 1,
          waitingPrefix: 0,
          prefilling: 1,
          decoding: 2,
          prefillBatches: 12,
          prefillRows: 24,
          decodeBatches: 400,
          decodeBatchesByWidth: { '1': 100, '2': 300 },
          decodeGapTargetMs: 25.0,
          contendedPrefillMs: { p50: 10, p95: 30, p99: 50, max: 75, total: 600, samples: 12 },
          prefillUnits: 18,
          boundCuts: 3,
          replans: 2,
        },
      ],
      dflash2States: {
        entries: 12,
        bytes: 4_000_000_000,
        checkpointEntries: 8,
        checkpointBytes: 2_000_000_000,
        inUse: 2,
        evictions: 3,
        checkpointEvictions: 1,
        diskEntries: 20,
        diskBytes: 10_000_000_000,
        offloads: 5,
        offloadFailures: 0,
        invalidations: 1,
        diskPromotions: 4,
        diskPromotionsSkipped: 0,
        diskStatePublications: 6,
        checkpointPublications: 9,
        replayStatePublications: 2,
        junctionMaterializations: 1,
        checkpointPublicationFailures: 0,
        replayStatePublicationFailures: 0,
        junctionMaterializationFailures: 0,
        deduplicatedStatePublications: 3,
        recycledStatePublications: 2,
        checkpointRetirements: 4,
        lazyJunctions: 1,
        disk: {
          mode: 'persistent',
          limitBytes: 64_000_000_000,
          heldBytes: 10_000_000_000,
          takenBack: 2,
          writeBehind: { waiting: 0, durable: 10, unneeded: 2, refused: 1 },
        },
      },
      decisions,
    };
    expect(Buffer.byteLength(JSON.stringify(govRec))).toBeGreaterThan(6000);
    sink.append(govRec);
    sink.append({ v: 1, k: 'exit', ts: T0 + 9000, pid: PID, startedAt: STARTED, uptimeMs: 123_456 });
    await sink.close();

    // Also append a malformed gov line that must be skipped without failing the file.
    const [fileName] = readdirSync(dir);
    appendFileSync(
      join(dir, fileName),
      `${JSON.stringify({ v: 1, k: 'gov', ts: T0 + 3000, pid: PID, startedAt: STARTED, pressure: 'invalid' })}\n`,
    );

    const res = await ingestRuntime(dash, dir);
    expect(res).toMatchObject({ files: 1, records: 5, pruned: 0, warnings: [] });

    expect(dash.db.select().from(runtimeProcs).all()[0]).toMatchObject({
      backend: 'metal',
      gpuName: 'Apple M5 Max',
      gpuCoreCount: 40,
      appleGpuGen: 16,
      metalNax: 1,
      cudaSmMajor: 0,
      cudaSmMinor: 0,
      isUnifiedMemory: 1,
      mlxVersion: '0.30.1',
      exitTs: T0 + 9000,
      uptimeMs: 123_456,
    });
    expect(dash.db.select().from(runtimeSamples).all()[0]).toMatchObject({
      physFootprint: 24_000_000_000,
      peakPhysFootprint: 28_000_000_000,
      swapUsed: 512_000_000,
      swapTotal: 4_000_000_000,
      diskReadBytes: 1_024_000_000,
      memorystatusLevel: 62,
      freeVramBytes: 0,
      dropped: 3,
      pipelinesCreatedWhileServing: 19,
    });
    expect(dash.db.select().from(runtimeSched).all()[0]).toMatchObject({
      prefillTokens: 4096,
      prefillMicros: 125_000,
      replans: 4,
    });
    const govRows = dash.db.select().from(runtimeGov).all();
    expect(govRows).toHaveLength(1);
    expect(govRows[0]).toMatchObject({
      procKey: `${STARTED}-${PID}`,
      ts: T0 + 2000,
      pressure: 'warning',
      hostPressure: 'critical',
      growthAllowed: 0,
      limitBytes: 96_000_000_000,
      chargedBytes: 88_000_000_000,
      headroomBytes: 8_000_000_000,
      replans: 5,
      resourceSuspensions: 2,
      resourceResumptions: 1,
      resourceTimeouts: 0,
      capacityExhausted: 1,
      metalOutOfMemory: 0,
      publicationsRefused: 7,
      deniedReservations: 4,
      sourceFile: fileName,
    });
    const detail = JSON.parse(govRows[0].detailJson!) as Record<string, unknown>;
    expect(detail).toMatchObject({
      ttftPartsMs: govRec.ttftPartsMs,
      decodeGapMs: govRec.decodeGapMs,
      decodeGapCauses: govRec.decodeGapCauses,
      claims: govRec.claims,
      resourceWaits: govRec.resourceWaits,
      accounts: govRec.accounts,
      scheduler: govRec.scheduler,
      dflash2States: govRec.dflash2States,
      decisions,
    });

    // Pruning the aged runtime file deletes runtime_gov rows and orphaned runtime_procs too.
    const old = (Date.now() - 15 * DAY_MS) / 1000;
    utimesSync(join(dir, fileName), old, old);
    const pruned = await ingestRuntime(dash, dir);
    expect(pruned.pruned).toBe(1);
    expect(dash.db.select().from(runtimeGov).all()).toHaveLength(0);
    expect(dash.db.select().from(runtimeProcs).all()).toHaveLength(0);
  });

  it('ingests v20 proc gitSha/envFlags and sample host memory, thermalState, and lowPowerMode with strict validation', async () => {
    const validProc = {
      v: 1,
      k: 'proc',
      ts: T0,
      pid: 4001,
      startedAt: STARTED,
      host: 'desktop',
      version: '0.0.35',
      gitSha: 'a1b2c3d4e5f60718293a4b5c6d7e8f9012345678',
      envFlags: {
        // Valid allowlisted keys in unsorted order:
        MLX_SCHED_WATERMARK_FRACTION: 0.85,
        MLX_QWEN4_PAGED: true,
        MLX_QWEN4_MAX_LANES: 8,
        MLX_QWEN4_KV_FORMAT: 'INT8',
        MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
        // Unlisted MLX_* and non-MLX keys must be dropped:
        MLX_UNLISTED_SECRET: 'foo',
        MLX_CUSTOM_FLAG: true,
        MLX_Z_FLAG: 'host-gate_1.2',
        HOME: '/Users/alice',
        mlx_lower: 1,
        MLX_: 'empty_suffix',
        // Wrong-type values and opaque filenames on allowlisted keys must be dropped:
        MLX_QWEN4_PREFILL_CHUNK: 'review-marker.txt',
        MLX_QWEN4_TREE_MAX_NODES: true,
        MLX_QWEN4_TREE_MIN_NODES: Number.NaN,
        MLX_QWEN4_TREE: 'review-marker.txt',
        MLX_QWEN4_CUDA_FAST: 1,
        MLX_QWEN4_SSD_KV: 'true',
      },
    };
    const validSample = {
      v: 1,
      k: 'sample',
      ts: T0 + 1000,
      pid: 4001,
      startedAt: STARTED,
      busy: true,
      hostAvailableBytes: 42_000_000_000,
      hostWiredBytes: 24_000_000_000,
      hostCompressorBytes: 3_500_000_000,
      thermalState: 'serious',
      lowPowerMode: true,
    };
    const falseLowPowerSample = {
      v: 1,
      k: 'sample',
      ts: T0 + 2000,
      pid: 4001,
      startedAt: STARTED,
      busy: false,
      hostAvailableBytes: 0,
      hostWiredBytes: 0,
      hostCompressorBytes: 0,
      thermalState: 'nominal',
      lowPowerMode: false,
    };
    const invalidSample = {
      v: 1,
      k: 'sample',
      ts: T0 + 3000,
      pid: 4001,
      startedAt: STARTED,
      busy: false,
      hostAvailableBytes: -10,
      hostWiredBytes: 12.5,
      hostCompressorBytes: 'big',
      thermalState: 'melting',
      lowPowerMode: 'yes',
    };
    // Proc with invalid gitSha and oversized valid envFlags (> 1024 bytes serialized) -> both become null.
    const oversizedFlags: Record<string, string | number | boolean> = {};
    for (const [key, spec] of Object.entries(ALLOWLISTED_PERF_ENV_SCHEMA)) {
      if (spec === 'boolean') oversizedFlags[key] = false;
      else if (spec === 'number') oversizedFlags[key] = 1.234567890123456e100;
      else oversizedFlags[key] = spec[1] ?? spec[0]!;
    }
    expect(Buffer.byteLength(JSON.stringify(oversizedFlags))).toBeGreaterThan(1024);
    const invalidProc = {
      v: 1,
      k: 'proc',
      ts: T0,
      pid: 4002,
      startedAt: STARTED,
      host: 'serve',
      version: '0.0.35',
      gitSha: 'ABCDEF1', // uppercase rejected
      envFlags: oversizedFlags,
    };
    // Proc with valid 7-char gitSha and ONLY unlisted keys / opaque filenames on allowlisted keys -> envFlagsJson becomes null.
    const onlyInvalidFlagsProc = {
      v: 1,
      k: 'proc',
      ts: T0,
      pid: 4003,
      startedAt: STARTED,
      host: 'serve',
      version: '0.0.35',
      gitSha: '0123456',
      envFlags: {
        MLX_UNLISTED_SECRET: 'foo',
        MLX_CUSTOM_FLAG: true,
        MLX_QWEN4_MAX_LANES: 'review-marker.txt',
        MLX_QWEN4_PAGED: 'review-marker.txt',
        MLX_QWEN4_KV_FORMAT: 'review-marker.txt',
        MLX_MTP_ADAPTIVE_DEPTH_MODE: 'review-marker.txt',
      },
    };

    mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dir, '2026-11-10-4001.jsonl'),
      `${[validProc, validSample, falseLowPowerSample, invalidSample, invalidProc, onlyInvalidFlagsProc]
        .map((r) => JSON.stringify(r))
        .join('\n')}\n`,
    );

    const res = await ingestRuntime(dash, dir);
    expect(res).toMatchObject({ files: 1, records: 6, pruned: 0, warnings: [] });

    const procsByPid = new Map(
      dash.db
        .select()
        .from(runtimeProcs)
        .all()
        .map((p) => [p.pid, p]),
    );
    expect(procsByPid.get(4001)).toMatchObject({
      gitSha: 'a1b2c3d4e5f60718293a4b5c6d7e8f9012345678',
      // Sorted key order, enum normalized lowercase, unlisted keys & invalid types stripped:
      envFlagsJson: JSON.stringify({
        MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
        MLX_QWEN4_KV_FORMAT: 'int8',
        MLX_QWEN4_MAX_LANES: 8,
        MLX_QWEN4_PAGED: true,
        MLX_SCHED_WATERMARK_FRACTION: 0.85,
      }),
    });
    expect(procsByPid.get(4001)?.envFlagsJson).not.toContain('review-marker.txt');
    expect(procsByPid.get(4002)).toMatchObject({
      gitSha: null,
      envFlagsJson: null,
    });
    expect(procsByPid.get(4003)).toMatchObject({
      gitSha: '0123456',
      envFlagsJson: null,
    });

    const samples = dash.db
      .select()
      .from(runtimeSamples)
      .all()
      .sort((a, b) => a.ts - b.ts);
    expect(samples).toHaveLength(3);
    expect(samples[0]).toMatchObject({
      hostAvailableBytes: 42_000_000_000,
      hostWiredBytes: 24_000_000_000,
      hostCompressorBytes: 3_500_000_000,
      thermalState: 'serious',
      lowPowerMode: 1,
    });
    expect(samples[1]).toMatchObject({
      hostAvailableBytes: 0,
      hostWiredBytes: 0,
      hostCompressorBytes: 0,
      thermalState: 'nominal',
      lowPowerMode: 0,
    });
    expect(samples[2]).toMatchObject({
      hostAvailableBytes: null,
      hostWiredBytes: null,
      hostCompressorBytes: null,
      thermalState: null,
      lowPowerMode: null,
    });
  });

  it('enforces the exact @mlx-node/server allowlist schema in pickEnvFlags, envFlagsJsonOrNull, and parseEnvFlags', () => {
    expect(Object.keys(ALLOWLISTED_PERF_ENV_SCHEMA).sort()).toEqual([...ALLOWLISTED_PERF_ENV_FLAGS].sort());

    const inherited = Object.assign(Object.create({ MLX_QWEN4_PAGED: true }), {
      MLX_QWEN4_MAX_LANES: 8,
      MLX_QWEN4_KV_FORMAT: '  INT8  ',
      MLX_MTP_ADAPTIVE_DEPTH_MODE: ' EV ',
      MLX_QWEN4_PREFILL_CHUNK: -0,
      MLX_UNLISTED_SECRET: 'foo',
      MLX_CUSTOM_FLAG: true,
      toString: 'bad',
    });
    const picked = pickEnvFlags(inherited);
    expect(picked).toEqual({
      MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
      MLX_QWEN4_KV_FORMAT: 'int8',
      MLX_QWEN4_MAX_LANES: 8,
      MLX_QWEN4_PREFILL_CHUNK: 0,
    });
    expect(Object.keys(picked!)).toEqual([
      'MLX_MTP_ADAPTIVE_DEPTH_MODE',
      'MLX_QWEN4_KV_FORMAT',
      'MLX_QWEN4_MAX_LANES',
      'MLX_QWEN4_PREFILL_CHUNK',
    ]);
    expect(Object.is(picked!.MLX_QWEN4_PREFILL_CHUNK, 0)).toBe(true);

    // Reject opaque filenames and wrong types on numeric, boolean, and enum allowlisted keys:
    const badOnly = {
      MLX_UNLISTED_SECRET: 'foo',
      MLX_CUSTOM_FLAG: true,
      MLX_QWEN4_MAX_LANES: 'review-marker.txt',
      MLX_QWEN4_PAGED: 'review-marker.txt',
      MLX_QWEN4_KV_FORMAT: 'review-marker.txt',
      MLX_MTP_ADAPTIVE_DEPTH_MODE: 'review-marker.txt',
      MLX_QWEN4_PREFILL_CHUNK: true,
      MLX_QWEN4_TREE: 1,
      MLX_SCHED_MAX_NUM_SEQS: Number.POSITIVE_INFINITY,
    };
    expect(pickEnvFlags(badOnly)).toBeNull();
    expect(envFlagsJsonOrNull(badOnly)).toBeNull();
    expect(parseEnvFlags(JSON.stringify(badOnly))).toBeNull();

    // Tampered SQLite JSON containing a mix of valid and invalid/unlisted entries drops the invalid ones:
    const mixedJson = JSON.stringify({
      MLX_UNLISTED_SECRET: 'foo',
      MLX_CUSTOM_FLAG: true,
      MLX_QWEN4_MAX_LANES: 'review-marker.txt',
      MLX_QWEN4_PAGED: true,
      MLX_QWEN4_KV_FORMAT: 'NVFP4',
      MLX_QWEN4_PREFILL_CHUNK: 2048,
    });
    expect(parseEnvFlags(mixedJson)).toEqual({
      MLX_QWEN4_KV_FORMAT: 'nvfp4',
      MLX_QWEN4_PAGED: true,
      MLX_QWEN4_PREFILL_CHUNK: 2048,
    });
  });

  it('collects and ingests the 4 non-path Qwen4 SSD KV env flags while rejecting invalid values and dropping MLX_QWEN4_SSD_KV_DIR', async () => {
    // Filesystem paths are strictly excluded from both server and dashboard allowlists.
    expect(ALLOWLISTED_PERF_ENV_FLAGS).not.toContain('MLX_QWEN4_SSD_KV_DIR');
    expect(Object.hasOwn(ALLOWLISTED_PERF_ENV_SCHEMA, 'MLX_QWEN4_SSD_KV_DIR')).toBe(false);

    // collectAllowlistedEnvFlags parses zero_off, number, and case-insensitive enum flags and drops MLX_QWEN4_SSD_KV_DIR.
    const collectedOff = collectAllowlistedEnvFlags({
      MLX_QWEN4_SSD_KV_LAYER_PREFILL: '0',
      MLX_QWEN4_SSD_KV_HOT_SLOTS: '256',
      MLX_QWEN4_SSD_KV_EVICT: ' CLOCK ',
      MLX_QWEN4_SSD_KV_PREFETCH: ' STEP_AHEAD ',
      MLX_QWEN4_SSD_KV_DIR: '/Users/alice/private/ssd-kv-cache',
    });
    expect(collectedOff).toEqual({
      MLX_QWEN4_SSD_KV_EVICT: 'clock',
      MLX_QWEN4_SSD_KV_HOT_SLOTS: 256,
      MLX_QWEN4_SSD_KV_LAYER_PREFILL: false,
      MLX_QWEN4_SSD_KV_PREFETCH: 'step_ahead',
    });

    const collectedOn = collectAllowlistedEnvFlags({
      MLX_QWEN4_SSD_KV_LAYER_PREFILL: '1',
      MLX_QWEN4_SSD_KV_HOT_SLOTS: '512',
      MLX_QWEN4_SSD_KV_EVICT: 'lru',
      MLX_QWEN4_SSD_KV_PREFETCH: 'auto',
      MLX_QWEN4_SSD_KV_DIR: '/tmp/ssd-kv',
    });
    expect(collectedOn).toEqual({
      MLX_QWEN4_SSD_KV_EVICT: 'lru',
      MLX_QWEN4_SSD_KV_HOT_SLOTS: 512,
      MLX_QWEN4_SSD_KV_LAYER_PREFILL: true,
      MLX_QWEN4_SSD_KV_PREFETCH: 'auto',
    });

    // Verify all valid MLX_QWEN4_SSD_KV_PREFETCH spellings matching Rust SsdKvPrefetchSetting::from_env.
    for (const prefetch of ['auto', '1', 'true', 'yes', 'on', 'step_ahead', '0', 'false', 'no', 'off']) {
      expect(collectAllowlistedEnvFlags({ MLX_QWEN4_SSD_KV_PREFETCH: prefetch.toUpperCase() })).toEqual({
        MLX_QWEN4_SSD_KV_PREFETCH: prefetch,
      });
      expect(pickEnvFlags({ MLX_QWEN4_SSD_KV_PREFETCH: ` ${prefetch.toUpperCase()} ` })).toEqual({
        MLX_QWEN4_SSD_KV_PREFETCH: prefetch,
      });
    }

    // Invalid values and path env vars are rejected by collectAllowlistedEnvFlags.
    expect(
      collectAllowlistedEnvFlags({
        MLX_QWEN4_SSD_KV_LAYER_PREFILL: '   ',
        MLX_QWEN4_SSD_KV_HOT_SLOTS: 'not-a-number',
        MLX_QWEN4_SSD_KV_EVICT: 'fifo',
        MLX_QWEN4_SSD_KV_PREFETCH: 'always',
        MLX_QWEN4_SSD_KV_DIR: '/var/tmp/ssd-kv',
      }),
    ).toBeUndefined();

    // pickEnvFlags / envFlagsJsonOrNull / parseEnvFlags accept valid values and reject invalid types/values and paths.
    expect(
      pickEnvFlags({
        MLX_QWEN4_SSD_KV_LAYER_PREFILL: true,
        MLX_QWEN4_SSD_KV_HOT_SLOTS: 128,
        MLX_QWEN4_SSD_KV_EVICT: 'LRU',
        MLX_QWEN4_SSD_KV_PREFETCH: '0',
        MLX_QWEN4_SSD_KV_DIR: '/Users/alice/private/ssd-kv-cache',
      }),
    ).toEqual({
      MLX_QWEN4_SSD_KV_EVICT: 'lru',
      MLX_QWEN4_SSD_KV_HOT_SLOTS: 128,
      MLX_QWEN4_SSD_KV_LAYER_PREFILL: true,
      MLX_QWEN4_SSD_KV_PREFETCH: '0',
    });

    const invalidSsdKv = {
      MLX_QWEN4_SSD_KV_LAYER_PREFILL: '0',
      MLX_QWEN4_SSD_KV_HOT_SLOTS: '256',
      MLX_QWEN4_SSD_KV_EVICT: 'random',
      MLX_QWEN4_SSD_KV_PREFETCH: '2',
      MLX_QWEN4_SSD_KV_DIR: '/Users/alice/private/ssd-kv-cache',
    };
    expect(pickEnvFlags(invalidSsdKv)).toBeNull();
    expect(envFlagsJsonOrNull(invalidSsdKv)).toBeNull();
    expect(parseEnvFlags(JSON.stringify(invalidSsdKv))).toBeNull();

    // End-to-end: collectAllowlistedEnvFlags -> RuntimeTrace -> ingestRuntime persists the 4 flags and drops DIR.
    const saved = process.env.MLX_AGENT_METRICS;
    process.env.MLX_AGENT_METRICS = '1';
    let sink: RuntimeTrace;
    try {
      sink = new RuntimeTrace({
        dir,
        proc: {
          ...PROC,
          pid: 5001,
          envFlags: collectedOff,
        },
      });
    } finally {
      if (saved === undefined) delete process.env.MLX_AGENT_METRICS;
      else process.env.MLX_AGENT_METRICS = saved;
    }
    sink.append(sample(T0, { pid: 5001 }));
    await sink.close();

    // Append raw JSONL proc lines exercising direct dashboard ingest with valid flags + DIR, and invalid-only + DIR.
    const [fileName] = readdirSync(dir);
    appendFileSync(
      join(dir, fileName),
      `${[
        {
          ...PROC,
          ts: T0 + 1000,
          pid: 5002,
          envFlags: {
            MLX_QWEN4_SSD_KV_LAYER_PREFILL: true,
            MLX_QWEN4_SSD_KV_HOT_SLOTS: 64,
            MLX_QWEN4_SSD_KV_EVICT: 'lru',
            MLX_QWEN4_SSD_KV_PREFETCH: '0',
            MLX_QWEN4_SSD_KV_DIR: '/Users/alice/private/ssd-kv-cache',
          },
        },
        {
          ...PROC,
          ts: T0 + 2000,
          pid: 5003,
          envFlags: {
            MLX_QWEN4_SSD_KV_LAYER_PREFILL: '1',
            MLX_QWEN4_SSD_KV_HOT_SLOTS: -Number.POSITIVE_INFINITY,
            MLX_QWEN4_SSD_KV_EVICT: 'fifo',
            MLX_QWEN4_SSD_KV_PREFETCH: 1,
            MLX_QWEN4_SSD_KV_DIR: '/Users/alice/private/ssd-kv-cache',
          },
        },
      ]
        .map((rec) => JSON.stringify(rec))
        .join('\n')}\n`,
    );

    const res = await ingestRuntime(dash, dir);
    expect(res).toMatchObject({ files: 1, records: 4, pruned: 0, warnings: [] });

    const procsByPid = new Map(
      dash.db
        .select()
        .from(runtimeProcs)
        .all()
        .map((p) => [p.pid, p]),
    );
    expect(procsByPid.get(5001)?.envFlagsJson).toBe(
      JSON.stringify({
        MLX_QWEN4_SSD_KV_EVICT: 'clock',
        MLX_QWEN4_SSD_KV_HOT_SLOTS: 256,
        MLX_QWEN4_SSD_KV_LAYER_PREFILL: false,
        MLX_QWEN4_SSD_KV_PREFETCH: 'step_ahead',
      }),
    );
    expect(procsByPid.get(5002)?.envFlagsJson).toBe(
      JSON.stringify({
        MLX_QWEN4_SSD_KV_EVICT: 'lru',
        MLX_QWEN4_SSD_KV_HOT_SLOTS: 64,
        MLX_QWEN4_SSD_KV_LAYER_PREFILL: true,
        MLX_QWEN4_SSD_KV_PREFETCH: '0',
      }),
    );
    expect(procsByPid.get(5002)?.envFlagsJson).not.toContain('MLX_QWEN4_SSD_KV_DIR');
    expect(procsByPid.get(5002)?.envFlagsJson).not.toContain('/Users/alice/private/ssd-kv-cache');
    expect(procsByPid.get(5003)?.envFlagsJson).toBeNull();
  });

  it('ingests memKvPool into runtime_samples.mem_kv_pool and stores NULL when absent or invalid', async () => {
    const sink = sinkAt(dir);
    sink.append(sample(T0, { memKvPool: 16_000_000_000 }));
    sink.append(sample(T0 + 5000, { memKvPool: 0 }));
    sink.append(sample(T0 + 10_000));
    await sink.close();

    const [fileName] = readdirSync(dir);
    appendFileSync(
      join(dir, fileName),
      [
        JSON.stringify({ ...sample(T0 + 15_000), memKvPool: -5 }),
        JSON.stringify({ ...sample(T0 + 20_000), memKvPool: '16GB' }),
        JSON.stringify({ ...sample(T0 + 25_000), memKvPool: null }),
      ].join('\n') + '\n',
    );

    await ingestRuntime(dash, dir);
    const rows = dash.db.select().from(runtimeSamples).all();
    expect(rows.map((r) => [r.ts - T0, r.memKvPool])).toEqual([
      [0, 16_000_000_000],
      [5000, 0],
      [10_000, null],
      [15_000, null],
      [20_000, null],
      [25_000, null],
    ]);
  });
});
