import {
  appendFileSync,
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  truncateSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  ALLOWLISTED_PERF_ENV_FLAGS,
  ALLOWLISTED_PERF_ENV_SCHEMA,
  collectAllowlistedEnvFlags,
  ENV_FLAGS_MAX_BYTES,
  gitShaOf,
  parseAllowlistedEnvFlagValue,
  RUNTIME_FILE_MAX_BYTES,
  RUNTIME_GOV_FILE_MAX_BYTES,
  RuntimeTrace,
  sanitizeEnvFlags,
  SINK_QUEUE_MAX,
  type RuntimeGovernorRecord,
  type RuntimeProcRecord,
  type RuntimeSampleRecord,
  type RuntimeSchedRecord,
  type RuntimeTraceRecord,
} from '../../packages/server/src/runtime-trace.js';

const DAY1 = Date.UTC(2026, 6, 21, 23, 59, 0);
const DAY2 = Date.UTC(2026, 6, 22, 0, 1, 0);

const PROC: Omit<RuntimeProcRecord, 'ts'> = {
  v: 1,
  k: 'proc',
  pid: process.pid,
  startedAt: DAY1 - 1000,
  host: 'serve',
  version: '0.0.0-test',
  port: 8080,
  wiredLimitBytes: 1,
  totalMemBytes: 2,
  chip: 'Test Chip',
};

function sample(ts: number, overrides: Partial<RuntimeSampleRecord> = {}): RuntimeSampleRecord {
  return {
    v: 1,
    k: 'sample',
    ts,
    pid: process.pid,
    startedAt: PROC.startedAt,
    dtMs: 0,
    busy: false,
    busyMs: 0,
    health: 'ok',
    memActive: 0,
    memPeak: 0,
    memCache: 0,
    rss: 0,
    inFlight: 0,
    queued: 0,
    resident: 0,
    dOk: 0,
    dError: 0,
    dCancelled: 0,
    dOutTokens: 0,
    dRejected: 0,
    ...overrides,
  };
}

function load(ts: number): RuntimeTraceRecord {
  return {
    v: 1,
    k: 'load',
    ts,
    pid: process.pid,
    startedAt: PROC.startedAt,
    model: 'm',
    modelType: 'qwen3_5',
    capability: 'chat',
    ms: 10,
    ok: true,
  };
}

function exit(ts: number): RuntimeTraceRecord {
  return { v: 1, k: 'exit', ts, pid: process.pid, startedAt: PROC.startedAt, uptimeMs: 5 };
}

function sched(ts: number): RuntimeSchedRecord {
  return {
    v: 1,
    k: 'sched',
    ts,
    pid: process.pid,
    startedAt: PROC.startedAt,
    model: 'm',
    turns: 1,
    blockCapacity: 64,
    allocatedBlocks: 8,
    freeBlocks: 56,
    reclaimableBlocks: 0,
    watermarkBlocks: 0,
    reservedBlocks: 0,
    memoryCapacityBytes: 1024,
    memoryWatermarkBytes: 0,
    reservedBlockBytes: 0,
    reservedStateBytes: 0,
    globalSteps: 1,
    admitted: 1,
    completed: 1,
    maxBatchOccupancy: 1,
    fusedGreedyEpilogueSteps: 0,
    admissionDeferredBlocks: 0,
    admissionDeferredState: 0,
    rowsAllocEvicted: 0,
    preemptions: 0,
    preemptionsRecompute: 0,
    preemptionsSsd: 0,
    ssdRestoreWaiting: 0,
    ssdRestoreBytes: 0,
    ssdRestoreWaitMs: 0,
    occHist: [[1, 1]],
  };
}

function gov(ts: number, overrides: Partial<RuntimeGovernorRecord> = {}): RuntimeGovernorRecord {
  return {
    v: 1,
    k: 'gov',
    ts,
    pid: process.pid,
    startedAt: PROC.startedAt,
    pressure: 'normal',
    hostPressure: 'normal',
    growthAllowed: true,
    limitBytes: 64_000_000_000,
    chargedBytes: 32_000_000_000,
    headroomBytes: 32_000_000_000,
    replans: 0,
    resourceSuspensions: 0,
    resourceResumptions: 0,
    resourceTimeouts: 0,
    capacityExhausted: 0,
    metalOutOfMemory: 0,
    publicationsRefused: 0,
    deniedReservations: 0,
    ...overrides,
  };
}

function readRecords(file: string): RuntimeTraceRecord[] {
  return readFileSync(file, 'utf8')
    .split('\n')
    .filter((line) => line.startsWith('{'))
    .map((line) => JSON.parse(line) as RuntimeTraceRecord);
}

describe('RuntimeTrace', () => {
  let dir: string;
  const savedEnv = process.env.MLX_AGENT_METRICS;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-runtime-trace-'));
    delete process.env.MLX_AGENT_METRICS;
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
    if (savedEnv === undefined) delete process.env.MLX_AGENT_METRICS;
    else process.env.MLX_AGENT_METRICS = savedEnv;
  });

  it('appends one line per record and rotates by UTC day with a proc header', async () => {
    const trace = new RuntimeTrace({ dir: join(dir, 'runtime'), proc: PROC });
    trace.append(sample(DAY1, { dtMs: 0 }));
    trace.append(sample(DAY1 + 1000, { dtMs: 1000 }));
    trace.append(sample(DAY2, { dtMs: 120_000 }));
    trace.append(exit(DAY2 + 1));
    await trace.close();

    const first = readRecords(trace.fileFor(DAY1));
    expect(trace.fileFor(DAY1)).toBe(join(dir, 'runtime', `2026-07-21-${process.pid}.jsonl`));
    expect(first.map((r) => r.k)).toEqual(['proc', 'sample', 'sample']);
    expect(first[0]).toEqual({ ...PROC, ts: DAY1 });
    const second = readRecords(trace.fileFor(DAY2));
    expect(second.map((r) => r.k)).toEqual(['proc', 'sample', 'exit']);
    expect(second[0]!.ts).toBe(DAY2);
    for (const line of readFileSync(trace.fileFor(DAY1), 'utf8').split('\n').filter(Boolean)) {
      expect(Buffer.byteLength(line)).toBeLessThan(4096);
    }
  });

  it('drops the oldest samples when the queue is full and reports the count', async () => {
    const trace = new RuntimeTrace({ dir, proc: PROC });
    trace.append(sample(DAY1, { dtMs: 0 }));
    trace.append(load(DAY1));
    const extra = 40;
    for (let i = 1; i <= SINK_QUEUE_MAX + extra; i++) trace.append(sample(DAY1, { dtMs: i }));
    // The first sample was already taken by the writer; the queue held the load plus the newest samples.
    expect(trace.takeDropped()).toBe(extra + 1);
    expect(trace.takeDropped()).toBe(0);
    // `close` gives the writer one second only, which is too short on a busy machine.
    await vi.waitFor(
      () => {
        const last = readRecords(trace.fileFor(DAY1)).at(-1);
        expect(last).toMatchObject({ k: 'sample', dtMs: SINK_QUEUE_MAX + extra });
      },
      { timeout: 20_000, interval: 20 },
    );
    await trace.close();

    const records = readRecords(trace.fileFor(DAY1));
    expect(records.filter((r) => r.k === 'load')).toHaveLength(1);
    const samples = records.filter((r): r is RuntimeSampleRecord => r.k === 'sample');
    expect(samples).toHaveLength(SINK_QUEUE_MAX);
    // Oldest dropped first: the survivors are the first one plus the newest run.
    expect(samples[0]!.dtMs).toBe(0);
    expect(samples[1]!.dtMs).toBe(extra + 2);
    expect(samples.at(-1)!.dtMs).toBe(SINK_QUEUE_MAX + extra);
  });

  it('stops sample appends past the size cap but keeps load and exit', async () => {
    const trace = new RuntimeTrace({ dir, proc: PROC });
    const file = trace.fileFor(DAY1);
    // A file already at the cap, ending on a line break.
    writeFileSync(file, '');
    truncateSync(file, RUNTIME_FILE_MAX_BYTES - 1);
    appendFileSync(file, '\n');

    trace.append(sample(DAY1));
    trace.append(load(DAY1));
    trace.append(sched(DAY1 + 1));
    trace.append(sample(DAY1 + 2));
    trace.append(exit(DAY1 + 3));
    await trace.close();

    expect(readRecords(file).map((r) => r.k)).toEqual(['proc', 'load', 'exit']);
    expect(trace.takeDropped()).toBe(3);
  });

  it('writes a proc header per process when two processes with one pid share a day file', async () => {
    const first = new RuntimeTrace({ dir, proc: PROC });
    first.append(sample(DAY1 - 5000));
    await first.close();
    const second = new RuntimeTrace({ dir, proc: { ...PROC, startedAt: DAY1 - 100, port: 9090 } });
    second.append(sample(DAY1, { startedAt: DAY1 - 100 }));
    second.append(sample(DAY1 + 1, { startedAt: DAY1 - 100 }));
    await second.close();

    const records = readRecords(first.fileFor(DAY1));
    expect(records.map((r) => [r.k, r.startedAt])).toEqual([
      ['proc', PROC.startedAt],
      ['sample', PROC.startedAt],
      ['proc', DAY1 - 100],
      ['sample', DAY1 - 100],
      ['sample', DAY1 - 100],
    ]);
    expect(records[2]).toMatchObject({ port: 9090, ts: DAY1 });
  });

  it('a torn tail does not swallow the next process proc header', async () => {
    const first = new RuntimeTrace({ dir, proc: PROC });
    first.append(sample(DAY1 - 5000));
    await first.close();
    const file = first.fileFor(DAY1);
    appendFileSync(file, JSON.stringify(sample(DAY1 - 4000)).slice(0, 40));

    const second = new RuntimeTrace({ dir, proc: { ...PROC, startedAt: DAY1 - 100, port: 9090 } });
    second.append(sample(DAY1, { startedAt: DAY1 - 100 }));
    await second.close();

    const parsed: Array<[string, number] | 'invalid'> = [];
    for (const line of readFileSync(file, 'utf8').split('\n')) {
      if (line.trim() === '') continue;
      try {
        const rec = JSON.parse(line) as RuntimeTraceRecord;
        parsed.push([rec.k, rec.startedAt]);
      } catch {
        parsed.push('invalid');
      }
    }
    expect(parsed).toEqual([
      ['proc', PROC.startedAt],
      ['sample', PROC.startedAt],
      'invalid',
      ['proc', DAY1 - 100],
      ['sample', DAY1 - 100],
    ]);
  });

  it('writes nothing when MLX_AGENT_METRICS is off', async () => {
    for (const value of ['0', 'false', 'off']) {
      process.env.MLX_AGENT_METRICS = value;
      const trace = new RuntimeTrace({ dir: join(dir, value), proc: PROC });
      expect(trace.enabled).toBe(false);
      trace.append(sample(DAY1));
      trace.append(exit(DAY1));
      await trace.close();
      expect(existsSync(join(dir, value))).toBe(false);
    }
    expect(readdirSync(dir)).toEqual([]);
  });

  it('persists gov records up to 16 KiB without dropping them at the 4 KiB regular line cap', async () => {
    const trace = new RuntimeTrace({
      dir,
      proc: { ...PROC, backend: 'metal', gpuName: 'Apple M4 Max', gpuCoreCount: 40 },
    });
    const decisions = Array.from({ length: 32 }, (_, i) => `decision-${i}: ${'x'.repeat(180)}`);
    trace.append({
      v: 1,
      k: 'gov',
      ts: DAY1,
      pid: process.pid,
      startedAt: PROC.startedAt,
      pressure: 'warning',
      hostPressure: 'normal',
      growthAllowed: false,
      limitBytes: 64_000_000_000,
      chargedBytes: 50_000_000_000,
      headroomBytes: 14_000_000_000,
      replans: 2,
      resourceSuspensions: 1,
      resourceResumptions: 1,
      resourceTimeouts: 0,
      capacityExhausted: 0,
      metalOutOfMemory: 0,
      publicationsRefused: 3,
      deniedReservations: 1,
      decisions,
    });
    await trace.close();

    const records = readRecords(trace.fileFor(DAY1));
    expect(records.map((r) => r.k)).toEqual(['proc', 'gov']);
    expect(records[0]).toMatchObject({ backend: 'metal', gpuName: 'Apple M4 Max', gpuCoreCount: 40 });
    expect(records[1]).toMatchObject({ k: 'gov', pressure: 'warning', replans: 2, publicationsRefused: 3 });
  });

  it('caps gov records at RUNTIME_GOV_FILE_MAX_BYTES, reports dropped, keeps sample/sched flowing, and resets on day rollover', async () => {
    const trace = new RuntimeTrace({ dir, proc: PROC });
    // Each gov line is ~15 KiB (< 16 KiB GOV_LINE_MAX_BYTES), so ~275 lines cross the 4 MiB sub-quota.
    const bigDecisions = Array.from({ length: 62 }, (_, i) => `d${String(i).padStart(2, '0')}-${'x'.repeat(230)}`);
    const template = gov(DAY1, { decisions: bigDecisions });
    const lineBytes = Buffer.byteLength(`${JSON.stringify(template)}\n`);
    expect(lineBytes).toBeGreaterThan(14 * 1024);
    expect(lineBytes).toBeLessThan(16 * 1024);

    const expectedFit = Math.floor(RUNTIME_GOV_FILE_MAX_BYTES / lineBytes);
    const totalToSend = expectedFit + 5;
    const drain = async () => {
      const pending = (trace as unknown as { draining: Promise<void> | null }).draining;
      if (pending !== null) await pending;
    };

    // Send in batches well below SINK_QUEUE_MAX so drops come strictly from the gov byte sub-quota.
    for (let i = 0; i < totalToSend; i++) {
      trace.append({ ...template, ts: DAY1 + i });
      if ((i + 1) % 100 === 0) await drain();
    }
    await drain();

    // Subsequent sample and sched records must STILL be written even after gov hits its 4 MiB cap.
    const droppedGov = trace.takeDropped();
    expect(droppedGov).toBe(totalToSend - expectedFit);
    trace.append(sample(DAY1 + totalToSend, { dropped: droppedGov }));
    trace.append(sched(DAY1 + totalToSend + 1));
    // Day rollover resets the per-file gov sub-quota so DAY2 accepts gov records again.
    trace.append(gov(DAY2));
    await trace.close();

    const day1Records = readRecords(trace.fileFor(DAY1));
    const day1Govs = day1Records.filter((r) => r.k === 'gov');
    expect(day1Govs).toHaveLength(expectedFit);
    expect(day1Govs.length * lineBytes).toBeLessThanOrEqual(RUNTIME_GOV_FILE_MAX_BYTES);
    const day1Samples = day1Records.filter((r): r is RuntimeSampleRecord => r.k === 'sample');
    expect(day1Samples).toHaveLength(1);
    expect(day1Samples[0]!.dropped).toBe(droppedGov);
    expect(day1Records.filter((r) => r.k === 'sched')).toHaveLength(1);
    expect(trace.takeDropped()).toBe(0);

    const day2Records = readRecords(trace.fileFor(DAY2));
    expect(day2Records.map((r) => r.k)).toEqual(['proc', 'gov']);
  });

  it('restores existing gov bytes when a new sink reopens a daily file', async () => {
    const bigDecisions = Array.from({ length: 62 }, (_, i) => `d${String(i).padStart(2, '0')}-${'x'.repeat(230)}`);
    const template = gov(DAY1, { decisions: bigDecisions });
    const lineBytes = Buffer.byteLength(`${JSON.stringify(template)}\n`);
    const expectedFit = Math.floor(RUNTIME_GOV_FILE_MAX_BYTES / lineBytes);

    const drainSink = async (sink: RuntimeTrace) => {
      const pending = (sink as unknown as { draining: Promise<void> | null }).draining;
      if (pending !== null) await pending;
    };

    // Sink #1 fills the daily file to one record below RUNTIME_GOV_FILE_MAX_BYTES, plus a non-gov
    // record containing the substring "gov" to verify only actual k:'gov' records count.
    const sink1 = new RuntimeTrace({ dir, proc: PROC });
    sink1.append({ ...(load(DAY1) as Extract<RuntimeTraceRecord, { k: 'load' }>), model: 'gov' });
    for (let i = 0; i < expectedFit - 1; i++) {
      sink1.append({ ...template, ts: DAY1 + i });
      if ((i + 1) % 100 === 0) await drainSink(sink1);
    }
    await sink1.close();
    expect(sink1.takeDropped()).toBe(0);

    // Sink #2 reopens the same daily file: only 1 more gov record fits; the rest must be dropped,
    // while sample and sched records continue writing cleanly.
    const sink2StartedAt = DAY1 - 100;
    const sink2 = new RuntimeTrace({ dir, proc: { ...PROC, startedAt: sink2StartedAt, port: 9091 } });
    for (let i = 0; i < 4; i++) {
      sink2.append({ ...template, ts: DAY1 + expectedFit + i, startedAt: sink2StartedAt });
    }
    await drainSink(sink2);
    expect(sink2.takeDropped()).toBe(3);

    sink2.append(sample(DAY1 + expectedFit + 10, { startedAt: sink2StartedAt, dropped: 3 }));
    sink2.append({ ...sched(DAY1 + expectedFit + 11), startedAt: sink2StartedAt });
    await sink2.close();
    expect(sink2.takeDropped()).toBe(0);

    // Sink #3 reopens the now-full daily file: every gov record is dropped, and sample/sched still write.
    const sink3StartedAt = DAY1 - 50;
    const sink3 = new RuntimeTrace({ dir, proc: { ...PROC, startedAt: sink3StartedAt, port: 9092 } });
    for (let i = 0; i < 3; i++) {
      sink3.append({ ...template, ts: DAY1 + expectedFit + 20 + i, startedAt: sink3StartedAt });
    }
    await drainSink(sink3);
    expect(sink3.takeDropped()).toBe(3);

    sink3.append(sample(DAY1 + expectedFit + 30, { startedAt: sink3StartedAt, dropped: 3 }));
    sink3.append({ ...sched(DAY1 + expectedFit + 31), startedAt: sink3StartedAt });
    await sink3.close();
    expect(sink3.takeDropped()).toBe(0);

    const file = sink1.fileFor(DAY1);
    const records = readRecords(file);
    const govRecords = records.filter((r) => r.k === 'gov');
    expect(govRecords).toHaveLength(expectedFit);

    let totalGovBytes = 0;
    const raw = readFileSync(file);
    let offset = 0;
    while (offset < raw.length) {
      const nl = raw.indexOf(0x0a, offset);
      const lineEnd = nl === -1 ? raw.length : nl;
      const nextOffset = nl === -1 ? raw.length : nl + 1;
      if (lineEnd > offset) {
        const rec = JSON.parse(raw.toString('utf8', offset, lineEnd)) as RuntimeTraceRecord;
        if (rec.k === 'gov') totalGovBytes += nextOffset - offset;
      }
      offset = nextOffset;
    }
    expect(totalGovBytes).toBe(expectedFit * lineBytes);
    expect(totalGovBytes).toBeLessThanOrEqual(RUNTIME_GOV_FILE_MAX_BYTES);

    const samples = records.filter((r): r is RuntimeSampleRecord => r.k === 'sample');
    expect(samples).toHaveLength(2);
    expect(samples.map((s) => s.startedAt)).toEqual([sink2StartedAt, sink3StartedAt]);
    expect(records.filter((r) => r.k === 'sched')).toHaveLength(2);
  });

  it('validates gitSha and allowlisted envFlags while rejecting secrets, paths, and oversize maps', async () => {
    for (const good of ['abcdef1', '0123456789abcdef', 'a'.repeat(40)]) {
      expect(gitShaOf(good)).toBe(good);
    }
    for (const bad of [
      '',
      'abc123',
      'a'.repeat(41),
      'ABCDEF1',
      'abcdefg',
      ' abcdef1',
      'abcdef1\n',
      '../abc1234',
      1234567,
      null,
      undefined,
    ]) {
      expect(gitShaOf(bad)).toBeUndefined();
    }

    expect(ALLOWLISTED_PERF_ENV_FLAGS).toEqual(Object.keys(ALLOWLISTED_PERF_ENV_SCHEMA));

    const parsed = collectAllowlistedEnvFlags({
      MLX_SERVER_AUTH_TOKEN: 'super-secret-token',
      MLX_LOG_DIR: '/Users/alice/private/logs',
      HOME: '/Users/alice',
      MLX_UNLISTED_KEY: '1',
      MLX_QWEN4_PAGED: 'true',
      MLX_SERVE_FORCE_SERIAL: '0',
      MLX_ENABLE_TF32: '1',
      MLX_PROFILE_DECODE: 'off',
      MLX_PIPELINE_COUNTER: 'ON',
      MLX_QWEN4_MAX_LANES: '8',
      MLX_QWEN4_PREFILL_CHUNK: '4096',
      MLX_SCHED_WATERMARK_FRACTION: '0.75',
      MLX_QWEN4_TREE_MIN_NODES: '-0',
      MLX_QWEN4_KV_FORMAT: '  INT8  ',
      MLX_MTP_ADAPTIVE_DEPTH_MODE: 'EV',
      // Unsafe / malformed / wrong-type values on allowlisted keys must be dropped.
      MLX_QWEN4_METAL_PREFILL_PASS_MS: '.5',
      MLX_QWEN4_CUDA_PREFILL_PASS_MS: '5.',
      MLX_QWEN4_TREE_MAX_NODES: '+8',
      MLX_SCHED_LONG_PREFILL_TOKENS: '1e4',
      MLX_QWEN4_TREE: 'has spaces',
      MLX_QWEN4_GPU_TREE: 'a'.repeat(33),
      MLX_QWEN4_SSD_KV: '..',
      MLX_MTP_CHAINED_CYCLES: 'foo=bar',
      MLX_SCHED_MAX_NUM_SEQS: '   ',
    });
    expect(parsed).toEqual({
      MLX_ENABLE_TF32: true,
      MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
      MLX_PIPELINE_COUNTER: true,
      MLX_PROFILE_DECODE: true,
      MLX_QWEN4_KV_FORMAT: 'int8',
      MLX_QWEN4_MAX_LANES: 8,
      MLX_QWEN4_PAGED: true,
      MLX_QWEN4_PREFILL_CHUNK: 4096,
      MLX_QWEN4_TREE_MIN_NODES: 0,
      MLX_SCHED_WATERMARK_FRACTION: 0.75,
      MLX_SERVE_FORCE_SERIAL: false,
    });
    expect(Object.keys(parsed!)).toEqual(Object.keys(parsed!).sort());

    // Presence-only semantics for MLX_PROFILE_DECODE match native `std::env::var().is_ok()`.
    expect(collectAllowlistedEnvFlags({ MLX_PROFILE_DECODE: '0' })).toEqual({ MLX_PROFILE_DECODE: true });
    expect(collectAllowlistedEnvFlags({ MLX_PROFILE_DECODE: '' })).toEqual({ MLX_PROFILE_DECODE: true });
    expect(collectAllowlistedEnvFlags({ MLX_PROFILE_DECODE: undefined })).toBeUndefined();
    expect(collectAllowlistedEnvFlags({})).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('presence', true)).toBe(true);
    expect(parseAllowlistedEnvFlagValue('presence', false)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('presence', '0')).toBeUndefined();
    expect(sanitizeEnvFlags({ MLX_PROFILE_DECODE: false })).toBeUndefined();
    expect(sanitizeEnvFlags({ MLX_PROFILE_DECODE: '0' })).toBeUndefined();
    expect(sanitizeEnvFlags({ MLX_PROFILE_DECODE: true })).toEqual({ MLX_PROFILE_DECODE: true });

    // Zero-off semantics for MLX_QWEN4_CUDA_FAST and MLX_ENABLE_TF32 match native `is_explicit_zero`
    // (precision.rs:223,244): only literal trimmed `'0'` disables them; any other non-empty string leaves them true.
    for (const key of ['MLX_QWEN4_CUDA_FAST', 'MLX_ENABLE_TF32'] as const) {
      expect(collectAllowlistedEnvFlags({ [key]: '0' })).toEqual({ [key]: false });
      expect(collectAllowlistedEnvFlags({ [key]: ' 0 ' })).toEqual({ [key]: false });
      expect(collectAllowlistedEnvFlags({ [key]: 'off' })).toEqual({ [key]: true });
      expect(collectAllowlistedEnvFlags({ [key]: 'false' })).toEqual({ [key]: true });
      expect(collectAllowlistedEnvFlags({ [key]: '1' })).toEqual({ [key]: true });
      expect(collectAllowlistedEnvFlags({ [key]: '' })).toBeUndefined();
      expect(collectAllowlistedEnvFlags({ [key]: '   ' })).toBeUndefined();
      expect(collectAllowlistedEnvFlags({ [key]: undefined })).toBeUndefined();
      expect(sanitizeEnvFlags({ [key]: false })).toEqual({ [key]: false });
      expect(sanitizeEnvFlags({ [key]: true })).toEqual({ [key]: true });
      expect(sanitizeEnvFlags({ [key]: '0' })).toBeUndefined();
      expect(sanitizeEnvFlags({ [key]: '1' })).toBeUndefined();
    }
    expect(parseAllowlistedEnvFlagValue('zero_off', true)).toBe(true);
    expect(parseAllowlistedEnvFlagValue('zero_off', false)).toBe(false);
    expect(parseAllowlistedEnvFlagValue('zero_off', '0')).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('zero_off', 0)).toBeUndefined();

    // Relative filenames and out-of-schema values on boolean, number, and enum keys are all dropped.
    expect(
      collectAllowlistedEnvFlags({
        MLX_UNLISTED_KEY: '1',
        MLX_QWEN4_MAX_LANES: 'review-marker.txt',
        MLX_QWEN4_PAGED: 'review-marker.txt',
        MLX_QWEN4_KV_FORMAT: 'review-marker.txt',
        MLX_MTP_ADAPTIVE_DEPTH_MODE: 'adaptive_v2.1-beta',
        MLX_QWEN4_TREE: '2',
        MLX_QWEN4_PREFILL_CHUNK: 'true',
      }),
    ).toBeUndefined();

    // Wrong JS primitive types are rejected by parseAllowlistedEnvFlagValue / sanitizeEnvFlags.
    expect(parseAllowlistedEnvFlagValue('boolean', 1)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('boolean', 0)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('boolean', 'review-marker.txt')).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('number', true)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('number', false)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('number', Number.NaN)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('number', Number.POSITIVE_INFINITY)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue('number', 'review-marker.txt')).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue(['bf16', 'int8', 'nvfp4', 'auto'], 8)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue(['bf16', 'int8', 'nvfp4', 'auto'], true)).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue(['bf16', 'int8', 'nvfp4', 'auto'], 'review-marker.txt')).toBeUndefined();
    expect(parseAllowlistedEnvFlagValue(['bf16', 'int8', 'nvfp4', 'auto'], 'INT8')).toBe('int8');
    expect(
      sanitizeEnvFlags({
        MLX_QWEN4_PAGED: 1,
        MLX_QWEN4_MAX_LANES: true,
        MLX_QWEN4_KV_FORMAT: 42,
        MLX_UNLISTED_KEY: 1,
      }),
    ).toBeUndefined();
    expect(sanitizeEnvFlags(['MLX_QWEN4_PAGED'])).toBeUndefined();

    // Size cap: filling every allowlisted env var with valid typed values stays <= ENV_FLAGS_MAX_BYTES in sorted order.
    const crowded: Record<string, string | number | boolean> = {};
    for (const [key, spec] of Object.entries(ALLOWLISTED_PERF_ENV_SCHEMA)) {
      if (spec === 'boolean' || spec === 'zero_off') crowded[key] = false;
      else if (spec === 'presence') crowded[key] = '1';
      else if (spec === 'number') crowded[key] = '123456789012345678901234';
      else crowded[key] = spec[1] ?? spec[0]!;
    }
    const capped = collectAllowlistedEnvFlags(crowded)!;
    const serializedBytes = Buffer.byteLength(JSON.stringify(capped), 'utf8');
    expect(serializedBytes).toBeLessThanOrEqual(ENV_FLAGS_MAX_BYTES);
    expect(Object.keys(capped).length).toBeGreaterThan(0);
    expect(Object.keys(capped).length).toBeLessThan(ALLOWLISTED_PERF_ENV_FLAGS.length);
    expect(Object.keys(capped)).toEqual([...ALLOWLISTED_PERF_ENV_FLAGS].sort().slice(0, Object.keys(capped).length));

    // RuntimeTrace constructor sanitizes proc.gitSha / proc.envFlags against the strict schema.
    const trace = new RuntimeTrace({
      dir,
      proc: {
        ...PROC,
        gitSha: 'deadbeef01',
        envFlags: {
          MLX_QWEN4_KV_FORMAT: 'INT8',
          MLX_QWEN4_MAX_LANES: '8',
          MLX_QWEN4_PAGED: 'true',
          MLX_MTP_ADAPTIVE_DEPTH_MODE: 'EV',
          MLX_QWEN4_PREFILL_CHUNK: 'review-marker.txt',
          MLX_QWEN4_TREE: 'review-marker.txt',
          MLX_UNLISTED_KEY: '1',
          MLX_SERVER_AUTH_TOKEN: 'must-not-land',
          MLX_LOG_DIR: '/secret/logs',
        } as Record<string, string | number | boolean>,
      },
    });
    trace.append(
      sample(DAY1, {
        hostAvailableBytes: 24_000_000_000,
        hostWiredBytes: 12_000_000_000,
        hostCompressorBytes: 1_500_000_000,
        thermalState: 'fair',
        lowPowerMode: false,
      }),
    );
    await trace.close();

    const raw = readFileSync(trace.fileFor(DAY1), 'utf8');
    expect(raw).not.toContain('must-not-land');
    expect(raw).not.toContain('/secret/logs');
    expect(raw).not.toContain('review-marker.txt');
    expect(raw).not.toContain('MLX_UNLISTED_KEY');
    const [procRec, sampleRec] = readRecords(trace.fileFor(DAY1));
    expect(procRec).toMatchObject({
      k: 'proc',
      gitSha: 'deadbeef01',
      envFlags: {
        MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
        MLX_QWEN4_KV_FORMAT: 'int8',
        MLX_QWEN4_MAX_LANES: 8,
        MLX_QWEN4_PAGED: true,
      },
    });
    expect(sampleRec).toMatchObject({
      k: 'sample',
      hostAvailableBytes: 24_000_000_000,
      hostWiredBytes: 12_000_000_000,
      hostCompressorBytes: 1_500_000_000,
      thermalState: 'fair',
      lowPowerMode: false,
    });
  });
});
