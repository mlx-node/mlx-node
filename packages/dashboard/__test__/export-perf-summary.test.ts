import { describe, expect, it } from 'vite-plus/test';

import type { CollectedTraceRecord, CollectedTurnSummary } from '../src/export/collect.js';
import type { EngineFacts, EngineRuntimeFacts, SetupHardware } from '../src/export/export.js';
import { buildPerfSummary, type PerfSummaryInput } from '../src/export/perf-summary.js';

const T0 = 1_800_000_000_000;
const SESSION_ID = '01b30000-0000-7000-8000-000000000001';
const SUB_ID = '01b30000-0000-7000-8000-000000000002';

function baseHardware(): SetupHardware {
  return {
    platform: 'darwin',
    release: '25.0.0',
    arch: 'arm64',
    chip: 'Apple M4 Max',
    memoryBytes: 128 * 1024 ** 3,
    diskFreeBytes: 250 * 1024 ** 3,
    gpu: {
      backend: 'metal',
      name: 'Apple M4 Max',
      coreCount: 40,
      appleGpuGen: 16,
      metalNax: true,
      cudaSm: null,
      totalMemoryBytes: 128 * 1024 ** 3,
      freeMemoryBytes: null,
      isUnifiedMemory: true,
      mlxVersion: '0.26.1',
    },
  };
}

function emptyRuntime(): EngineRuntimeFacts {
  return { procs: [], loads: [], sched: [] };
}

function makeInput(overrides: Partial<PerfSummaryInput> = {}): PerfSummaryInput {
  return {
    sessionId: SESSION_ID,
    mode: 'work',
    model: 'qwen3.5-27b',
    knownModel: {
      id: 'qwen3.5-27b',
      format: 'mlx',
      variant: '4bit',
      family: 'qwen3_5',
      contextWindow: 131072,
    },
    hardware: baseHardware(),
    engine: null,
    runtime: emptyRuntime(),
    samples: [],
    governorRows: [],
    traceRecords: [],
    turnSummaries: [],
    subagentCount: 0,
    perfMetricsEnabled: false,
    ...overrides,
  };
}

describe('buildPerfSummary', () => {
  it('computes clean rollup, waterfall, and zero anomalies for a healthy session with /perf-metrics off', () => {
    const traceRecords: CollectedTraceRecord[] = [
      {
        sessionId: SESSION_ID,
        isSubagent: false,
        row: {
          trace_id: 'tr-1',
          ts: T0 + 2_000,
          client_call: 'turn',
          client_turn: 0,
          model: 'qwen3.5-27b',
          model_id: 'qwen3.5-27b',
          outcome: 'ok',
          finish_reason: 'stop',
          duration_ms: 2_000,
          queue_ms: 5,
          load_wait_ms: 0,
          wait_ms: 4,
          slot_ms: 1,
          prepare_ms: 20,
          ttft_ms: 400,
          prefill_ms: 350,
          prefill_tokens: 1000,
          decode_elapsed_ms: 1600,
          decode_tps: 62.5,
          prompt_tokens: 1000,
          cached_tokens: 0,
          output_tokens: 100,
          reasoning_tokens: 20,
          tool_call_count: 0,
          ctx_window: 131072,
          mem_active_bytes: 20 * 1024 ** 3,
          mem_peak_bytes: 24 * 1024 ** 3,
          mem_cache_bytes: 2 * 1024 ** 3,
          mtp_cycles: 40,
          mtp_mean_accepted: 2.5,
          mtp_mean_depth: 3.0,
          mtp_accept_by_pos: JSON.stringify([0.9, 0.8, 0.7]),
          turnConfig: { kvFormat: 'int8', paged: true, modelVariant: '4bit', modelFormat: 'mlx' },
        },
      },
      {
        sessionId: SESSION_ID,
        isSubagent: false,
        row: {
          trace_id: 'tr-2',
          ts: T0 + 5_000,
          client_call: 'turn',
          client_turn: 1,
          model: 'qwen3.5-27b',
          model_id: 'qwen3.5-27b',
          outcome: 'ok',
          finish_reason: 'stop',
          duration_ms: 1_500,
          queue_ms: 2,
          wait_ms: 3,
          slot_ms: 0,
          ttft_ms: 200,
          prefill_ms: 150,
          prefill_tokens: 300,
          decode_elapsed_ms: 1300,
          decode_tps: 70,
          prompt_tokens: 1300,
          cached_tokens: 1000,
          output_tokens: 91,
          reasoning_tokens: 10,
          tool_call_count: 1,
          ctx_window: 131072,
          mem_active_bytes: 21 * 1024 ** 3,
          mem_peak_bytes: 25 * 1024 ** 3,
          mtp_cycles: 20,
          mtp_mean_accepted: 2.2,
          mtp_mean_depth: 3.0,
          mtp_accept_by_pos: JSON.stringify([0.85, 0.75, 0.6]),
        },
      },
    ];

    const summary = buildPerfSummary(
      makeInput({
        traceRecords,
        contextUsed: 1391,
        endUsed: 1391,
        runtime: {
          procs: [
            {
              procKey: `${T0 - 5000}-100`,
              pid: 100,
              startedAt: T0 - 5000,
              host: 'desktop',
              version: '0.0.30',
              chip: 'Apple M4 Max',
              wiredLimitBytes: 100 * 1024 ** 3,
              totalMemBytes: 128 * 1024 ** 3,
              backend: 'metal',
              gpuName: 'Apple M4 Max',
              gpuCoreCount: 40,
              appleGpuGen: 16,
              metalNax: true,
              cudaSmMajor: null,
              cudaSmMinor: null,
              isUnifiedMemory: true,
              mlxVersion: '0.26.1',
              gitSha: null,
              envFlags: null,
              firstTs: T0 - 5000,
              lastTs: T0 + 5500,
              exitTs: null,
              uptimeMs: null,
            },
          ],
          loads: [],
          sched: [],
        },
      }),
    );

    expect(summary.version).toBe(1);
    expect(summary.device.wiredLimitBytes).toBe(100 * 1024 ** 3);
    expect(summary.device.mlxVersion).toBe('0.26.1');
    expect(summary.session).toMatchObject({
      id: SESSION_ID,
      mode: 'work',
      model: 'qwen3.5-27b',
      modelVariant: '4bit',
      modelFormat: 'mlx',
      ctxWindow: 131072,
      kvFormat: 'int8',
      paged: true,
      perfMetricsEnabled: false,
      tracedPerfTurns: 0,
      totalTurns: 2,
      contextUsed: 1391,
      endUsed: 1391,
    });
    expect(summary.rollup.tokens).toEqual({
      promptTokens: 2300,
      cachedTokens: 1000,
      cacheHitPct: 43.5,
      outputTokens: 191,
      reasoningTokens: 30,
      toolCalls: 1,
    });
    expect(summary.rollup.latency.ttftMs).toEqual({ count: 2, median: 300, p95: 390, max: 400 });
    expect(summary.rollup.latency.decodeTps).toEqual({ count: 2, median: 66.25, p95: 69.63, max: 70 });
    expect(summary.rollup.latency.itlMs).toBeNull();
    expect(summary.rollup.memory.peakMlxBytes).toBe(25 * 1024 ** 3);
    expect(summary.rollup.memory.wiredLimitPct).toBe(25);
    expect(summary.rollup.mtp).toEqual({
      totalCycles: 60,
      meanAccepted: 2.4,
      meanDepth: 3,
      acceptByPosMean: [0.8833, 0.7833, 0.6667],
    });
    expect(summary.turns).toHaveLength(2);
    expect(summary.turns[0]!.traceId).toBe('tr-1');
    expect(summary.turns[1]!.cacheHitPct).toBe(76.9);
    expect(summary.anomalies).toEqual([]);
  });

  it('captures /perf-metrics ITL, topPhases, expert residency, and flags every bottleneck anomaly accurately', () => {
    const traceRecords: CollectedTraceRecord[] = [
      {
        sessionId: SESSION_ID,
        isSubagent: false,
        row: {
          trace_id: 'tr-a',
          ts: T0 + 2_000,
          client_call: 'turn',
          client_turn: 0,
          model: 'Qwen4-35B-A3B',
          outcome: 'ok',
          finish_reason: 'stop',
          duration_ms: 2_000,
          queue_ms: 400,
          load_wait_ms: 200,
          wait_ms: 50,
          slot_ms: 50,
          slot_reason: 'memory',
          ttft_ms: 900,
          prefill_ms: 200,
          prefill_tokens: 1000,
          decode_elapsed_ms: 1100,
          decode_tps: 8.5,
          prompt_tokens: 1000,
          cached_tokens: 0,
          output_tokens: 40,
          reasoning_tokens: 0,
          mem_active_bytes: 88 * 1024 ** 3,
          mem_peak_bytes: 95 * 1024 ** 3,
          pipelines_created: 4,
          mtp_cycles: 10,
          mtp_mean_accepted: 1.2,
          mtp_mean_depth: 3,
          expert_residency: 'host-gate',
          slotHits: 900,
          slotMisses: 100,
          fillCalls: 12,
          fillMicros: 65_000,
          fillReadBytes: 4_000_000,
          routeMissTokens: 15,
          routeReplays: 3,
          perf_metrics: 1,
          perfDetail: {
            itlMs: {
              samples: 40,
              mean: 110,
              p50: 45,
              p95: 320,
              p99: 680,
              max: 850,
              stallsOver500Ms: 2,
              topStalls: [{ tokenIndex: 12, ms: 850 }],
            },
            ttftPartsMs: { ownPrefill: 200, claimWait: 100, decode: 0, otherPrefill: 0 },
            decodeGapCauses: {
              prefillUnit: 1,
              claimWait: 1,
              ssdRead: 2,
              poolRelease: 0,
              replan: 0,
              other: 0,
              prefillMs: 40,
            },
            profilePhases: Array.from({ length: 10 }, (_, i) => ({
              name: `phase_${i}`,
              totalMs: (i + 1) * 10,
              count: 5,
            })),
            turnMem: { physFootprint: 92 * 1024 ** 3, swapUsed: 512 * 1024 ** 2, diskReadBytesDelta: 12_000_000 },
            turnGovDelta: {
              replans: 2,
              resourceSuspensions: 1,
              resourceTimeouts: 0,
              deniedReservations: 1,
              metalOutOfMemory: 1,
              publicationsRefused: 2,
            },
          },
        },
      },
      {
        sessionId: SESSION_ID,
        isSubagent: false,
        row: {
          trace_id: 'tr-b',
          ts: T0 + 12_000,
          client_call: 'turn',
          client_turn: 1,
          model: 'Qwen4-35B-A3B',
          outcome: 'error',
          error_code: 'E_OOM',
          finish_reason: 'error',
          duration_ms: 500,
          prompt_tokens: 2000,
          cached_tokens: 200, // 10% cache hit on turn 2!
          output_tokens: 0,
          perf_metrics: 1,
        },
      },
    ];

    const turnSummaries: CollectedTurnSummary[] = [
      {
        sessionId: SESSION_ID,
        isSubagent: false,
        turns: [],
        transcript: [
          {
            kind: 'tool',
            ts: T0 + 2_500,
            endTs: T0 + 10_500, // 8,000 ms tool execution > 2,500 ms root model time!
            id: 'call_1',
            name: 'bash',
            title: 'bash',
            status: 'completed',
          },
        ],
      },
    ];

    const engine: EngineFacts = {
      status: 'running',
      supervisor: null,
      processes: [
        {
          status: 'running',
          ageMs: 100,
          pid: 100,
          startedAt: T0 - 5000,
          host: 'desktop',
          version: '0.0.30',
          formFactor: 'laptop',
          persistPagedCache: true,
          coldCapture: null,
          health: 'degraded',
          mem: {
            active: 88 * 1024 ** 3,
            peak: 95 * 1024 ** 3,
            cache: 1024 ** 3,
            wiredLimit: 100 * 1024 ** 3,
            rss: 96 * 1024 ** 3,
          },
          governor: {
            pressure: 'critical',
            hostPressure: 'warning',
            growthAllowed: false,
            hostSpareBytes: 1024 ** 3,
            hostSpareReserveBytes: 4 * 1024 ** 3,
            hostHeadroomBytes: 0,
            publicationsRefused: 2,
            diskStatePublications: 0,
            deniedReservations: 1,
            metalOutOfMemory: 1,
          },
          rates: { windowMs: 10_000, outputTps: 8.5, prefillTps: 500 },
          counters: { ok: 1, error: 1, cancelled: 0, outputTokens: 40, loads: 1, rejected: 0 },
          models: [],
        },
      ],
    };

    const samples = [
      { proc_key: 'p1', ts: T0, swap_used: 100 * 1024 ** 2, disk_read_bytes: 1_000_000, rss: 80 * 1024 ** 3 },
      { proc_key: 'p1', ts: T0 + 5_000, swap_used: 300 * 1024 ** 2, disk_read_bytes: 25_000_000, rss: 97 * 1024 ** 3 },
    ];

    const runtime: EngineRuntimeFacts = {
      procs: [],
      loads: [],
      sched: [
        {
          procKey: 'p1',
          ts: T0 + 12_500,
          model: 'Qwen4-35B-A3B',
          blockCapacity: 2048,
          allocatedBlocks: 2000,
          freeBlocks: 48,
          reclaimableBlocks: 0,
          watermarkBlocks: 32,
          reservedBlocks: 0,
          memoryCapacityBytes: 16 * 1024 ** 3,
          memoryWatermarkBytes: 512 * 1024 ** 2,
          reservedBlockBytes: 0,
          reservedStateBytes: 0,
          globalSteps: 500,
          admitted: 2,
          completed: 2,
          maxBatchOccupancy: 2,
          fusedGreedyEpilogueSteps: 0,
          admissionDeferredBlocks: 2,
          admissionDeferredState: 1,
          rowsAllocEvicted: 3,
          preemptions: 2,
          preemptionsRecompute: 1,
          preemptionsSsd: 1,
          ssdRestoreWaiting: 0,
          ssdRestoreBytes: 65536,
          ssdRestoreWaitMs: 250,
          prefillTokens: 3000,
          prefillMicros: 400_000,
          replans: 3,
          turns: 2,
          occHist: [
            [1, 400],
            [2, 100],
          ],
          delta: {
            baselineTs: T0 - 1000,
            globalSteps: 500,
            admitted: 2,
            completed: 2,
            preemptions: 2,
            preemptionsRecompute: 1,
            preemptionsSsd: 1,
            admissionDeferredBlocks: 2,
            admissionDeferredState: 1,
            rowsAllocEvicted: 3,
            ssdRestoreBytes: 65536,
            ssdRestoreWaitMs: 250,
            prefillTokens: 3000,
            prefillMicros: 400_000,
            replans: 3,
            turns: 2,
            occHistDelta: [
              [1, 400],
              [2, 100],
            ],
          },
        },
      ],
    };

    const summary = buildPerfSummary(
      makeInput({
        model: 'Qwen4-35B-A3B',
        engine,
        runtime,
        samples,
        traceRecords,
        turnSummaries,
        perfMetricsEnabled: true,
      }),
    );

    expect(summary.session.perfMetricsEnabled).toBe(true);
    expect(summary.session.tracedPerfTurns).toBe(2);
    expect(summary.rollup.latency.itlMs).toEqual({
      samples: 40,
      weightedMeanMs: 110,
      weightedTurnP50Ms: 45,
      worstTurnP95Ms: 320,
      worstTurnP99Ms: 680,
      maxMs: 850,
      totalStallsOver500Ms: 2,
    });
    expect(summary.rollup.memory.swapDeltaBytes).toBe(200 * 1024 ** 2);
    expect(summary.rollup.memory.diskReadBytesDelta).toBe(24_000_000);
    expect(summary.rollup.memory.wiredLimitPct).toBe(95);
    expect(summary.rollup.expertResidency).toEqual({
      residency: 'host-gate',
      slotHitRate: 0.9,
      fillCalls: 12,
      fillMs: 65,
      fillReadBytes: 4_000_000,
      routeMissTokens: 15,
      routeReplays: 3,
    });
    expect(summary.turns[0]!.topPhases).toHaveLength(8);
    expect(summary.turns[0]!.topPhases![0]).toMatchObject({ name: 'phase_9', totalMs: 100 });
    expect(summary.turns[0]!.slotReason).toBe('memory');
    expect(summary.turns[1]!.errorCode).toBe('E_OOM');

    const kinds = new Set(summary.anomalies.map((a) => a.kind));
    expect(kinds).toEqual(
      new Set([
        'low_cache_hit',
        'high_wait',
        'decode_stalls',
        'slow_decode',
        'low_mtp_acceptance',
        'memory_pressure',
        'scheduler_contention',
        'expert_streaming_pressure',
        'pipeline_compile_while_serving',
        'tool_dominated_session',
        'turn_errors',
      ]),
    );
  });

  it('falls back to TurnMetric[] when SQLite has no traces for the session', () => {
    const summary = buildPerfSummary(
      makeInput({
        subagentCount: 1,
        turnSummaries: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            turns: [
              {
                promptId: 'p1',
                ts: T0 + 1000,
                inputTokens: 800,
                outputTokens: 60,
                cachedTokens: 0,
                reasoningTokens: 0,
                elapsedMs: 1000,
                ttftMs: 250,
                prefillMs: 200,
                prefillTokens: 800,
                prefillCalls: 1,
                modelCalls: 1,
                decodeTps: 45,
                model: 'qwen3.5-27b',
              },
            ],
            transcript: [],
          },
          {
            sessionId: SUB_ID,
            isSubagent: true,
            turns: [
              {
                promptId: 'p-sub',
                ts: T0 + 1500,
                inputTokens: 400,
                outputTokens: 30,
                cachedTokens: 300,
                reasoningTokens: 5,
                elapsedMs: 500,
                ttftMs: 120,
                prefillMs: 80,
                prefillTokens: 100,
                prefillCalls: 1,
                modelCalls: 1,
                decodeTps: 50,
                model: 'qwen3.5-27b',
              },
            ],
            transcript: [],
          },
        ],
      }),
    );

    expect(summary.session.totalTurns).toBe(1);
    expect(summary.session.subagentCount).toBe(1);
    expect(summary.turns).toHaveLength(2);
    expect(summary.turns[1]!.isSubagent).toBe(true);
    expect(summary.rollup.tokens.promptTokens).toBe(1200);
    expect(summary.rollup.tokens.cachedTokens).toBe(300);
    expect(summary.rollup.latency.ttftMs?.count).toBe(2);
    expect(summary.rollup.latency.prefillTps?.count).toBe(2);
  });

  it('does not double-count shared process-wide OOMs or disk reads across overlapping turns (with and without runtime_gov)', () => {
    const overlappingTraces: CollectedTraceRecord[] = [
      {
        sessionId: SESSION_ID,
        isSubagent: false,
        row: {
          trace_id: 'tr-overlap-1',
          ts: T0 + 3_000,
          pid: 4242,
          duration_ms: 2_000, // [T0 + 1000, T0 + 3000]
          outcome: 'ok',
          finish_reason: 'stop',
          prompt_tokens: 500,
          cached_tokens: 0,
          output_tokens: 50,
          perf_metrics: 1,
          perfDetail: {
            turnMem: { diskReadBytesDelta: 10_000_000 },
            turnGovDelta: {
              replans: 1,
              resourceSuspensions: 1,
              resourceTimeouts: 0,
              deniedReservations: 1,
              metalOutOfMemory: 1,
              publicationsRefused: 1,
            },
          },
        },
      },
      {
        sessionId: SUB_ID,
        isSubagent: true,
        row: {
          trace_id: 'tr-overlap-2',
          ts: T0 + 4_000,
          pid: 4242,
          duration_ms: 2_000, // [T0 + 2000, T0 + 4000] overlaps tr-overlap-1 on same PID!
          outcome: 'ok',
          finish_reason: 'stop',
          prompt_tokens: 500,
          cached_tokens: 0,
          output_tokens: 50,
          perf_metrics: 1,
          perfDetail: {
            turnMem: { diskReadBytesDelta: 10_000_000 },
            turnGovDelta: {
              replans: 1,
              resourceSuspensions: 1,
              resourceTimeouts: 0,
              deniedReservations: 1,
              metalOutOfMemory: 1,
              publicationsRefused: 1,
            },
          },
        },
      },
    ];

    // 1. With authoritative runtime_gov & runtime_samples present: always prefer runtime series, never Math.max(turnSum, runtimeDelta).
    const withRuntime = buildPerfSummary(
      makeInput({
        traceRecords: overlappingTraces,
        samples: [
          { proc_key: 'p4242', ts: T0 + 500, disk_read_bytes: 5_000_000 },
          { proc_key: 'p4242', ts: T0 + 4_500, disk_read_bytes: 15_000_000 },
        ],
        governorRows: [
          {
            proc_key: 'p4242',
            ts: T0 + 500,
            replans: 2,
            resource_suspensions: 0,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 0,
            publications_refused: 0,
            denied_reservations: 0,
          },
          {
            proc_key: 'p4242',
            ts: T0 + 4_500,
            replans: 3,
            resource_suspensions: 1,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 1,
            publications_refused: 1,
            denied_reservations: 1,
          },
        ],
      }),
    );
    expect(withRuntime.rollup.schedulerAndGovernor.metalOutOfMemory).toBe(1);
    expect(withRuntime.rollup.schedulerAndGovernor.replans).toBe(1);
    expect(withRuntime.rollup.schedulerAndGovernor.resourceSuspensions).toBe(1);
    expect(withRuntime.rollup.schedulerAndGovernor.publicationsRefused).toBe(1);
    expect(withRuntime.rollup.schedulerAndGovernor.deniedReservations).toBe(1);
    expect(withRuntime.rollup.memory.diskReadBytesDelta).toBe(10_000_000);

    // 2. Without runtime_gov / runtime_samples: overlapping cluster on same PID takes cluster max (1, not 2).
    const withoutRuntime = buildPerfSummary(
      makeInput({
        traceRecords: overlappingTraces,
      }),
    );
    expect(withoutRuntime.rollup.schedulerAndGovernor.metalOutOfMemory).toBe(1);
    expect(withoutRuntime.rollup.schedulerAndGovernor.replans).toBe(1);
    expect(withoutRuntime.rollup.schedulerAndGovernor.resourceSuspensions).toBe(1);
    expect(withoutRuntime.rollup.schedulerAndGovernor.publicationsRefused).toBe(1);
    expect(withoutRuntime.rollup.schedulerAndGovernor.deniedReservations).toBe(1);
    expect(withoutRuntime.rollup.memory.diskReadBytesDelta).toBe(10_000_000);

    // 3. Adding a non-overlapping later turn on the same PID with another OOM sums across disjoint clusters (1 + 1 = 2).
    const withDisjoint = buildPerfSummary(
      makeInput({
        traceRecords: [
          ...overlappingTraces,
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-later-3',
              ts: T0 + 10_000,
              pid: 4242,
              duration_ms: 1_000, // [T0 + 9000, T0 + 10000] disjoint from [T0 + 1000, T0 + 4000]
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 500,
              cached_tokens: 0,
              output_tokens: 50,
              perf_metrics: 1,
              perfDetail: {
                turnMem: { diskReadBytesDelta: 4_000_000 },
                turnGovDelta: {
                  replans: 1,
                  resourceSuspensions: 0,
                  resourceTimeouts: 0,
                  deniedReservations: 0,
                  metalOutOfMemory: 1,
                  publicationsRefused: 0,
                },
              },
            },
          },
        ],
      }),
    );
    expect(withDisjoint.rollup.schedulerAndGovernor.metalOutOfMemory).toBe(2);
    expect(withDisjoint.rollup.memory.diskReadBytesDelta).toBe(14_000_000);
  });

  it('reports honest ITL rollup fields when 1,000 fast intervals combine with 1 short stall turn', () => {
    const summary = buildPerfSummary(
      makeInput({
        perfMetricsEnabled: true,
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-fast',
              ts: T0 + 10_000,
              duration_ms: 10_000,
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 500,
              cached_tokens: 0,
              output_tokens: 1001,
              perf_metrics: 1,
              perfDetail: {
                itlMs: {
                  samples: 1000,
                  mean: 10,
                  p50: 10,
                  p95: 12,
                  p99: 15,
                  max: 20,
                  stallsOver500Ms: 0,
                },
              },
            },
          },
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-stall',
              ts: T0 + 12_000,
              duration_ms: 1_000,
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 500,
              cached_tokens: 450,
              output_tokens: 2,
              perf_metrics: 1,
              perfDetail: {
                itlMs: {
                  samples: 1,
                  mean: 1000,
                  p50: 1000,
                  p95: 1000,
                  p99: 1000,
                  max: 1000,
                  stallsOver500Ms: 1,
                },
              },
            },
          },
        ],
      }),
    );

    const itl = summary.rollup.latency.itlMs!;
    expect(itl).toEqual({
      samples: 1001,
      weightedMeanMs: 10.99,
      weightedTurnP50Ms: 10.99,
      worstTurnP95Ms: 1000,
      worstTurnP99Ms: 1000,
      maxMs: 1000,
      totalStallsOver500Ms: 1,
    });
    expect('p50' in itl).toBe(false);
    expect('p95' in itl).toBe(false);
    expect('p99' in itl).toBe(false);
  });

  it('computes deltas for cumulative pipelines_created_while_serving and decodeGapCauses without false anomalies', () => {
    const gapSnapshot = (gaps: number) => ({
      prefillUnit: { gaps, ms: gaps * 12 },
      claimWait: { gaps: 0, ms: 0 },
      ssdRead: { gaps: 0, ms: 0 },
      poolRelease: { gaps: 0, ms: 0 },
      replan: { gaps: 0, ms: 0 },
      other: { gaps: 0, ms: 0 },
      prefillMs: gaps * 12,
    });

    // 1. Flat cumulative counters [7, 7, 7] and unchanged decodeGapCauses 5 -> 5 => 0 delta, 0 anomalies!
    const flatSummary = buildPerfSummary(
      makeInput({
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-flat-1',
              ts: T0 + 3_000,
              pid: 500,
              duration_ms: 2_000,
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 500,
              cached_tokens: 0,
              output_tokens: 50,
            },
          },
        ],
        runtime: {
          procs: [
            {
              procKey: `${T0 - 10_000}-500`,
              pid: 500,
              startedAt: T0 - 10_000,
              host: 'desktop',
              version: '0.0.31',
              chip: 'Apple M4 Max',
              wiredLimitBytes: 100 * 1024 ** 3,
              totalMemBytes: 128 * 1024 ** 3,
              backend: 'metal',
              gpuName: 'Apple M4 Max',
              gpuCoreCount: 40,
              appleGpuGen: 16,
              metalNax: true,
              cudaSmMajor: null,
              cudaSmMinor: null,
              isUnifiedMemory: true,
              mlxVersion: '0.26.1',
              gitSha: null,
              envFlags: null,
              firstTs: T0 - 10_000,
              lastTs: T0 + 4_000,
              exitTs: null,
              uptimeMs: null,
            },
          ],
          loads: [],
          sched: [],
        },
        samples: [
          { proc_key: `${T0 - 10_000}-500`, ts: T0 + 500, pipelines_created_while_serving: 7 },
          { proc_key: `${T0 - 10_000}-500`, ts: T0 + 2_000, pipelines_created_while_serving: 7 },
          { proc_key: `${T0 - 10_000}-500`, ts: T0 + 3_500, pipelines_created_while_serving: 7 },
        ],
        governorRows: [
          {
            proc_key: `${T0 - 10_000}-500`,
            ts: T0 + 500,
            pressure: 'normal',
            host_pressure: 'normal',
            replans: 4,
            resource_suspensions: 0,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 0,
            publications_refused: 0,
            denied_reservations: 0,
            decodeGapCauses: gapSnapshot(5),
          },
          {
            proc_key: `${T0 - 10_000}-500`,
            ts: T0 + 3_500,
            pressure: 'normal',
            host_pressure: 'normal',
            replans: 4,
            resource_suspensions: 0,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 0,
            publications_refused: 0,
            denied_reservations: 0,
            decodeGapCauses: gapSnapshot(5),
          },
        ],
      }),
    );

    expect(flatSummary.rollup.schedulerAndGovernor.pipelinesCreated).toBe(0);
    expect(flatSummary.anomalies).toEqual([]);

    // 2. Single gov snapshot with lifetime decodeGapCauses=5 (< 2 snapshots) must NOT emit a false decode_stalls anomaly.
    const singleGovSummary = buildPerfSummary(
      makeInput({
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-single-gov',
              ts: T0 + 2_000,
              pid: 501,
              duration_ms: 1_000,
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 500,
              cached_tokens: 0,
              output_tokens: 50,
            },
          },
        ],
        governorRows: [
          {
            proc_key: `${T0 - 5_000}-501`,
            ts: T0 + 1_500,
            pressure: 'normal',
            host_pressure: 'normal',
            replans: 9,
            resource_suspensions: 0,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 0,
            publications_refused: 0,
            denied_reservations: 0,
            decodeGapCauses: gapSnapshot(5),
          },
        ],
      }),
    );
    expect(singleGovSummary.anomalies).toEqual([]);

    // 3. Real growth 5 -> 8 decode gaps and 7 -> 10 pipelines DOES report delta 3 and flags both anomalies!
    const grownSummary = buildPerfSummary(
      makeInput({
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-grown',
              ts: T0 + 3_000,
              pid: 502,
              duration_ms: 2_000,
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 500,
              cached_tokens: 0,
              output_tokens: 50,
            },
          },
        ],
        samples: [
          { proc_key: `${T0 - 5_000}-502`, ts: T0 + 500, pipelines_created_while_serving: 7 },
          { proc_key: `${T0 - 5_000}-502`, ts: T0 + 3_500, pipelines_created_while_serving: 10 },
        ],
        governorRows: [
          {
            proc_key: `${T0 - 5_000}-502`,
            ts: T0 + 500,
            pressure: 'normal',
            host_pressure: 'normal',
            replans: 1,
            resource_suspensions: 0,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 0,
            publications_refused: 0,
            denied_reservations: 0,
            decodeGapCauses: gapSnapshot(5),
          },
          {
            proc_key: `${T0 - 5_000}-502`,
            ts: T0 + 3_500,
            pressure: 'normal',
            host_pressure: 'normal',
            replans: 1,
            resource_suspensions: 0,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 0,
            publications_refused: 0,
            denied_reservations: 0,
            decodeGapCauses: gapSnapshot(8),
          },
        ],
      }),
    );
    expect(grownSummary.rollup.schedulerAndGovernor.pipelinesCreated).toBe(3);
    expect(grownSummary.anomalies.find((a) => a.kind === 'decode_stalls')?.metrics.governorDecodeGaps).toBe(3);
    expect(
      grownSummary.anomalies.find((a) => a.kind === 'pipeline_compile_while_serving')?.metrics.pipelinesCreated,
    ).toBe(3);
  });

  it('selects runtime vs turn delta per process lifetime so an old process never suppresses a crashed/restarted process', () => {
    const oldProcKey = `${T0 - 20_000}-1001`;
    const newProcKey = `${T0 + 5_000}-1002`;

    const summary = buildPerfSummary(
      makeInput({
        runtime: {
          procs: [
            {
              procKey: oldProcKey,
              pid: 1001,
              startedAt: T0 - 20_000,
              host: 'desktop',
              version: '0.0.31',
              chip: 'Apple M4 Max',
              wiredLimitBytes: 100 * 1024 ** 3,
              totalMemBytes: 128 * 1024 ** 3,
              backend: 'metal',
              gpuName: 'Apple M4 Max',
              gpuCoreCount: 40,
              appleGpuGen: 16,
              metalNax: true,
              cudaSmMajor: null,
              cudaSmMinor: null,
              isUnifiedMemory: true,
              mlxVersion: '0.26.1',
              gitSha: null,
              envFlags: null,
              firstTs: T0 - 20_000,
              lastTs: T0 + 4_000,
              exitTs: T0 + 4_000,
              uptimeMs: 24_000,
            },
            {
              procKey: newProcKey,
              pid: 1002,
              startedAt: T0 + 5_000,
              host: 'desktop',
              version: '0.0.31',
              chip: 'Apple M4 Max',
              wiredLimitBytes: 100 * 1024 ** 3,
              totalMemBytes: 128 * 1024 ** 3,
              backend: 'metal',
              gpuName: 'Apple M4 Max',
              gpuCoreCount: 40,
              appleGpuGen: 16,
              metalNax: true,
              cudaSmMajor: null,
              cudaSmMinor: null,
              isUnifiedMemory: true,
              mlxVersion: '0.26.1',
              gitSha: null,
              envFlags: null,
              firstTs: T0 + 5_000,
              lastTs: T0 + 8_000,
              exitTs: null,
              uptimeMs: null,
            },
          ],
          loads: [],
          sched: [],
        },
        // Old process has 2 flat runtime samples and 2 flat gov snapshots (0 OOM, 0 disk read, 0 pipelines).
        samples: [
          { proc_key: oldProcKey, ts: T0, disk_read_bytes: 1_000, pipelines_created_while_serving: 7 },
          { proc_key: oldProcKey, ts: T0 + 3_500, disk_read_bytes: 1_000, pipelines_created_while_serving: 7 },
          // New process crashed after emitting only 1 sample (< 2 -> cannot establish delta!).
          { proc_key: newProcKey, ts: T0 + 6_000, disk_read_bytes: 0, pipelines_created_while_serving: 0 },
        ],
        governorRows: [
          {
            proc_key: oldProcKey,
            ts: T0,
            pressure: 'normal',
            host_pressure: 'normal',
            replans: 2,
            resource_suspensions: 0,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 0,
            publications_refused: 0,
            denied_reservations: 0,
          },
          {
            proc_key: oldProcKey,
            ts: T0 + 3_500,
            pressure: 'normal',
            host_pressure: 'normal',
            replans: 2,
            resource_suspensions: 0,
            resource_timeouts: 0,
            capacity_exhausted: 0,
            metal_out_of_memory: 0,
            publications_refused: 0,
            denied_reservations: 0,
          },
        ],
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-old-ok',
              ts: T0 + 3_000,
              pid: 1001,
              duration_ms: 2_000,
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 500,
              cached_tokens: 0,
              output_tokens: 50,
            },
          },
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-new-crash',
              ts: T0 + 8_000,
              pid: 1002,
              duration_ms: 2_000,
              outcome: 'error',
              error_code: 'E_OOM',
              finish_reason: 'error',
              prompt_tokens: 600,
              cached_tokens: 450,
              output_tokens: 0,
              pipelines_created: 3,
              perf_metrics: 1,
              perfDetail: {
                turnMem: { diskReadBytesDelta: 5_000 },
                turnGovDelta: {
                  replans: 2,
                  resourceSuspensions: 1,
                  resourceTimeouts: 0,
                  deniedReservations: 0,
                  metalOutOfMemory: 1,
                  publicationsRefused: 0,
                },
              },
            },
          },
        ],
      }),
    );

    expect(summary.rollup.schedulerAndGovernor.metalOutOfMemory).toBe(1);
    expect(summary.rollup.schedulerAndGovernor.replans).toBe(2);
    expect(summary.rollup.schedulerAndGovernor.resourceSuspensions).toBe(1);
    expect(summary.rollup.schedulerAndGovernor.pipelinesCreated).toBe(3);
    expect(summary.rollup.memory.diskReadBytesDelta).toBe(5_000);
    expect(summary.anomalies.some((a) => a.kind === 'memory_pressure')).toBe(true);
  });

  it('falls back to turn evidence when two flat runtime samples predate the end of the failing turn', () => {
    const summary = buildPerfSummary(
      makeInput({
        runtime: {
          procs: [
            {
              procKey: 'p-live',
              pid: 5151,
              startedAt: T0 - 10_000,
              host: 'desktop',
              version: '0.0.33',
              chip: 'Apple M4',
              wiredLimitBytes: 30_000_000_000,
              totalMemBytes: 36_000_000_000,
              backend: 'metal',
              gpuName: 'Apple M4',
              gpuCoreCount: 20,
              appleGpuGen: 16,
              metalNax: false,
              cudaSmMajor: null,
              cudaSmMinor: null,
              isUnifiedMemory: true,
              mlxVersion: '0.33.0',
              gitSha: null,
              envFlags: null,
              firstTs: T0 - 5_000,
              lastTs: T0 + 15_000,
              exitTs: null,
              uptimeMs: null,
            },
          ],
          loads: [],
          sched: [],
        },
        // Two flat pre-failure samples ending at T0 + 2_000, before the failing turn settles at T0 + 8_000.
        samples: [
          { proc_key: 'p-live', ts: T0 + 500, disk_read_bytes: 1_000, pipelines_created_while_serving: 2 },
          { proc_key: 'p-live', ts: T0 + 2_000, disk_read_bytes: 1_000, pipelines_created_while_serving: 2 },
        ],
        governorRows: [
          {
            proc_key: 'p-live',
            ts: T0 + 500,
            metal_out_of_memory: 0,
            replans: 0,
            decodeGapCauses: { prefillUnit: { gaps: 0, ms: 0 } },
          },
          {
            proc_key: 'p-live',
            ts: T0 + 2_000,
            metal_out_of_memory: 0,
            replans: 0,
            decodeGapCauses: { prefillUnit: { gaps: 0, ms: 0 } },
          },
        ],
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-late-fail',
              ts: T0 + 8_000,
              pid: 5151,
              duration_ms: 4_000,
              outcome: 'error',
              error_code: 'E_OOM',
              finish_reason: 'error',
              prompt_tokens: 600,
              cached_tokens: 0,
              output_tokens: 10,
              pipelines_created: 3,
              perf_metrics: 1,
              perfDetail: {
                turnMem: { diskReadBytesDelta: 5_000 },
                decodeGapCauses: { prefillUnit: 2, claimWait: 0, ssdRead: 0, poolRelease: 0, replan: 0, other: 0 },
                turnGovDelta: {
                  replans: 1,
                  resourceSuspensions: 0,
                  resourceTimeouts: 0,
                  deniedReservations: 0,
                  metalOutOfMemory: 1,
                  publicationsRefused: 0,
                },
              },
            },
          },
        ],
      }),
    );

    expect(summary.rollup.schedulerAndGovernor.metalOutOfMemory).toBe(1);
    expect(summary.rollup.schedulerAndGovernor.pipelinesCreated).toBe(3);
    expect(summary.rollup.memory.diskReadBytesDelta).toBe(5_000);
    expect(summary.anomalies.some((a) => a.kind === 'memory_pressure')).toBe(true);
    expect(summary.anomalies.some((a) => a.kind === 'pipeline_compile_while_serving')).toBe(true);
    expect(summary.anomalies.some((a) => a.kind === 'decode_stalls')).toBe(true);
  });

  it('adds turn deltas from disjoint intervals outside partial runtime coverage and treats finish_reason=length as normal', () => {
    const summary = buildPerfSummary(
      makeInput({
        runtime: {
          procs: [
            {
              procKey: 'p-part',
              pid: 99,
              startedAt: T0 - 10_000,
              host: 'desktop',
              version: '0.0.33',
              chip: 'Apple M4',
              wiredLimitBytes: 30_000_000_000,
              totalMemBytes: 36_000_000_000,
              backend: 'metal',
              gpuName: 'Apple M4',
              gpuCoreCount: 20,
              appleGpuGen: 16,
              metalNax: false,
              cudaSmMajor: null,
              cudaSmMinor: null,
              isUnifiedMemory: true,
              mlxVersion: '0.33.0',
              gitSha: null,
              envFlags: null,
              firstTs: T0 - 5_000,
              lastTs: T0 + 10_000,
              exitTs: null,
              uptimeMs: null,
            },
          ],
          loads: [],
          sched: [],
        },
        samples: [
          { proc_key: 'p-part', ts: T0, disk_read_bytes: 100 },
          { proc_key: 'p-part', ts: T0 + 2_000, disk_read_bytes: 300 }, // +200 inside [T0, T0+2000]
        ],
        governorRows: [
          { proc_key: 'p-part', ts: T0, metal_out_of_memory: 0 },
          { proc_key: 'p-part', ts: T0 + 2_000, metal_out_of_memory: 1 }, // +1 inside [T0, T0+2000]
        ],
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-early',
              ts: T0 + 1_500,
              pid: 99,
              duration_ms: 1_500, // [T0, T0+1500] covered by [T0, T0+2000]
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 500,
              cached_tokens: 0,
              output_tokens: 50,
              decode_tps: 40,
            },
          },
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-capped-ok',
              ts: T0 + 8_000,
              pid: 99,
              duration_ms: 4_000, // [T0+4000, T0+8000] disjoint from [T0, T0+2000]
              outcome: 'ok',
              finish_reason: 'length',
              prompt_tokens: 500,
              cached_tokens: 0,
              output_tokens: 100,
              decode_tps: 40,
              perf_metrics: 1,
              perfDetail: {
                turnMem: { diskReadBytesDelta: 100 },
                turnGovDelta: {
                  replans: 0,
                  resourceSuspensions: 0,
                  resourceTimeouts: 0,
                  deniedReservations: 0,
                  metalOutOfMemory: 1,
                  publicationsRefused: 0,
                },
              },
            },
          },
        ],
      }),
    );

    expect(summary.rollup.schedulerAndGovernor.metalOutOfMemory).toBe(2);
    expect(summary.rollup.memory.diskReadBytesDelta).toBe(300);
    expect(summary.anomalies.some((a) => a.kind === 'turn_errors')).toBe(false);
  });

  it('applies TurnMetric[] fallback to uncovered sessions and uncovered turns without double-counting traced turns', () => {
    const summary = buildPerfSummary(
      makeInput({
        subagentCount: 1,
        // Subagent has local engine trace (turn 1 only); root has no traces at all (e.g. cloud model).
        traceRecords: [
          {
            sessionId: SUB_ID,
            isSubagent: true,
            row: {
              trace_id: 'tr-sub-1',
              ts: T0 + 3_000,
              client_call: 'turn',
              client_turn: 1,
              model: 'qwen3.5-27b',
              outcome: 'ok',
              finish_reason: 'stop',
              duration_ms: 800,
              prompt_tokens: 400,
              cached_tokens: 200,
              output_tokens: 40,
              decode_tps: 55,
            },
          },
        ],
        turnSummaries: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            turns: [
              {
                promptId: 'root-p0',
                ts: T0 + 1_000,
                inputTokens: 1_000,
                outputTokens: 100,
                cachedTokens: 0,
                reasoningTokens: 0,
                elapsedMs: 1_000,
                ttftMs: 200,
                prefillMs: 150,
                prefillTokens: 1_000,
                prefillCalls: 1,
                modelCalls: 1,
                decodeTps: 60,
                model: 'cloud-model',
              },
            ],
            transcript: [],
          },
          {
            sessionId: SUB_ID,
            isSubagent: true,
            turns: [
              {
                promptId: 'sub-p0',
                ts: T0 + 2_000,
                inputTokens: 300,
                outputTokens: 30,
                cachedTokens: 100,
                reasoningTokens: 0,
                elapsedMs: 600,
                ttftMs: 100,
                prefillMs: 80,
                prefillTokens: 200,
                prefillCalls: 1,
                modelCalls: 1,
                decodeTps: 50,
                model: 'qwen3.5-27b',
              },
              {
                promptId: 'sub-p1',
                ts: T0 + 3_000,
                inputTokens: 400,
                outputTokens: 40,
                cachedTokens: 200,
                reasoningTokens: 0,
                elapsedMs: 800,
                ttftMs: 120,
                prefillMs: 90,
                prefillTokens: 200,
                prefillCalls: 1,
                modelCalls: 1,
                decodeTps: 55,
                model: 'qwen3.5-27b',
              },
            ],
            transcript: [],
          },
        ],
      }),
    );

    // Expect 3 total turns: root-p0 (fallback), sub-p0 (fallback for uncovered turn 0), tr-sub-1 (trace for turn 1)
    expect(summary.turns.map((t) => t.traceId)).toEqual(['root-p0', 'sub-p0', 'tr-sub-1']);
    expect(summary.rollup.tokens.promptTokens).toBe(1_700);
    expect(summary.rollup.tokens.cachedTokens).toBe(300);
    expect(summary.rollup.tokens.outputTokens).toBe(170);
  });

  it('rolls up always-on perfDetail and v20 trace fields even when perf_metrics is 0/absent', () => {
    const pk = `${T0 - 5000}-777`;
    const summary = buildPerfSummary(
      makeInput({
        perfMetricsEnabled: false,
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-always-on',
              proc_key: pk,
              pid: 777,
              start_ts: T0 + 500,
              first_token_ts: T0 + 900,
              ts: T0 + 2_000,
              duration_ms: 1_200,
              client_call: 'turn',
              client_turn: 0,
              model: 'qwen3.5-27b',
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 1_000,
              cached_tokens: 600,
              prefix_match_source: 'ram_state',
              prefix_prompt_diverged: 'message',
              prefix_diverge_msg_index: 5,
              output_tokens: 40,
              decode_tps: 40,
              perf_metrics: 0,
              perfDetail: {
                itlMs: {
                  samples: 39,
                  mean: 30,
                  p50: 20,
                  p95: 80,
                  p99: 650,
                  max: 650,
                  stallsOver500Ms: 1,
                  topStalls: [{ tokenIndex: 15, ms: 650, offsetMs: 750 }],
                },
                ttftPartsMs: { ownPrefill: 350, claimWait: 50, decode: 0, otherPrefill: 0 },
                decodeGapCauses: {
                  prefillUnit: 1,
                  claimWait: 0,
                  ssdRead: 0,
                  poolRelease: 0,
                  replan: 0,
                  other: 0,
                  prefillMs: 30,
                },
                turnMem: { physFootprint: 20_000_000_000, diskReadBytesDelta: 4_096 },
                turnGovDelta: {
                  replans: 1,
                  resourceSuspensions: 0,
                  resourceTimeouts: 0,
                  deniedReservations: 0,
                  metalOutOfMemory: 0,
                  publicationsRefused: 0,
                },
              },
            },
          },
        ],
      }),
    );

    expect(summary.session.perfMetricsEnabled).toBe(false);
    expect(summary.session.tracedPerfTurns).toBe(0);
    expect(summary.session.firstTs).toBe(T0 + 500);
    expect(summary.session.lastTs).toBe(T0 + 2_000);
    expect(summary.rollup.latency.itlMs).toMatchObject({
      samples: 39,
      maxMs: 650,
      totalStallsOver500Ms: 1,
    });
    expect(summary.rollup.memory.diskReadBytesDelta).toBe(4_096);
    expect(summary.rollup.schedulerAndGovernor.replans).toBe(1);
    expect(summary.turns[0]).toMatchObject({
      traceId: 'tr-always-on',
      startTs: T0 + 500,
      firstTokenTs: T0 + 900,
      prefixMatchSource: 'ram_state',
      prefixPromptDiverged: 'message',
      prefixDivergeMsgIndex: 5,
      itlMs: {
        samples: 39,
        max: 650,
        topStalls: [{ tokenIndex: 15, ms: 650, offsetMs: 750 }],
      },
      ttftPartsMs: { ownPrefill: 350, claimWait: 50, decode: 0, otherPrefill: 0 },
    });
    expect(summary.anomalies.some((a) => a.kind === 'decode_stalls')).toBe(true);
  });

  it('falls back to pid + lifetime matching when trace proc_key is absent from runtime.procs so disk reads are not double-counted', () => {
    const sharedPid = 53_210;
    const realKey = `${T0 - 120_000}-${sharedPid}`;
    const unresolvedKey = `${T0 - 10_000}-${sharedPid}`;
    const recycledKey = `${T0 + 20_000}-${sharedPid}`;

    const summary = buildPerfSummary(
      makeInput({
        runtime: {
          procs: [
            {
              procKey: realKey,
              pid: sharedPid,
              startedAt: T0 - 120_000,
              host: 'embedded',
              version: '0.0.35',
              chip: 'Apple M4 Max',
              wiredLimitBytes: 100 * 1024 ** 3,
              totalMemBytes: 128 * 1024 ** 3,
              backend: 'metal',
              gpuName: 'Apple M4 Max',
              gpuCoreCount: 40,
              appleGpuGen: 16,
              metalNax: true,
              cudaSmMajor: null,
              cudaSmMinor: null,
              isUnifiedMemory: true,
              mlxVersion: '0.26.1',
              gitSha: null,
              envFlags: null,
              firstTs: T0 - 120_000,
              lastTs: T0 + 5_000,
              exitTs: T0 + 5_000,
              uptimeMs: 125_000,
            },
            {
              procKey: recycledKey,
              pid: sharedPid,
              startedAt: T0 + 20_000,
              host: 'embedded',
              version: '0.0.35',
              chip: 'Apple M4 Max',
              wiredLimitBytes: 100 * 1024 ** 3,
              totalMemBytes: 128 * 1024 ** 3,
              backend: 'metal',
              gpuName: 'Apple M4 Max',
              gpuCoreCount: 40,
              appleGpuGen: 16,
              metalNax: true,
              cudaSmMajor: null,
              cudaSmMinor: null,
              isUnifiedMemory: true,
              mlxVersion: '0.26.1',
              gitSha: null,
              envFlags: null,
              firstTs: T0 + 20_000,
              lastTs: T0 + 30_000,
              exitTs: null,
              uptimeMs: null,
            },
          ],
          loads: [],
          sched: [],
        },
        samples: [
          { proc_key: realKey, ts: T0 - 3_000, disk_read_bytes: 5_000_000 },
          { proc_key: realKey, ts: T0 + 1_000, disk_read_bytes: 15_000_000 },
          { proc_key: recycledKey, ts: T0 + 21_000, disk_read_bytes: 0 },
          { proc_key: recycledKey, ts: T0 + 25_000, disk_read_bytes: 0 },
        ],
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-unresolved-proc-key',
              proc_key: unresolvedKey,
              pid: sharedPid,
              start_ts: T0 - 2_000,
              ts: T0,
              duration_ms: 2_000,
              client_call: 'turn',
              client_turn: 0,
              model: 'qwen3.5-27b',
              outcome: 'ok',
              finish_reason: 'stop',
              prompt_tokens: 400,
              cached_tokens: 0,
              output_tokens: 40,
              perf_metrics: 1,
              perfDetail: {
                turnMem: { diskReadBytesDelta: 10_000_000 },
              },
            },
          },
        ],
      }),
    );

    // Must resolve the unresolved proc_key to `realKey` via PID + lifetime and prefer its
    // authoritative sample delta (10_000_000), never double-counting turn + sample (20_000_000).
    expect(summary.rollup.memory.diskReadBytesDelta).toBe(10_000_000);
  });

  it('rates prefillTps on own_prefill_ms while ignoring perfDetail.ttftPartsMs.ownPrefill and keeping wall prefillMs intact', () => {
    const summary = buildPerfSummary(
      makeInput({
        traceRecords: [
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-own-col',
              ts: T0 + 2_000,
              client_call: 'turn',
              client_turn: 0,
              model: 'Qwen4-35B-A3B',
              outcome: 'ok',
              finish_reason: 'stop',
              duration_ms: 3_000,
              ttft_ms: 2_200,
              prefill_ms: 2_000,
              own_prefill_ms: 400,
              prefill_tokens: 4_000,
              prompt_tokens: 4_000,
              cached_tokens: 0,
              output_tokens: 20,
              perfDetail: {
                ttftPartsMs: { ownPrefill: 950, claimWait: 0, decode: 1050, otherPrefill: 0 },
              },
            },
          },
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-legacy-detail-only',
              ts: T0 + 5_000,
              client_call: 'turn',
              client_turn: 1,
              model: 'Qwen4-35B-A3B',
              outcome: 'ok',
              finish_reason: 'stop',
              duration_ms: 3_000,
              ttft_ms: 2_200,
              prefill_ms: 2_000,
              prefill_tokens: 4_000,
              prompt_tokens: 4_000,
              cached_tokens: 0,
              output_tokens: 20,
              perfDetail: {
                ttftPartsMs: { ownPrefill: 500, claimWait: 0, decode: 1500, otherPrefill: 0 },
              },
            },
          },
          {
            sessionId: SESSION_ID,
            isSubagent: false,
            row: {
              trace_id: 'tr-wall-fallback',
              ts: T0 + 8_000,
              client_call: 'turn',
              client_turn: 2,
              model: 'Qwen4-35B-A3B',
              outcome: 'ok',
              finish_reason: 'stop',
              duration_ms: 3_000,
              ttft_ms: 2_200,
              prefill_ms: 2_000,
              prefill_tokens: 4_000,
              prompt_tokens: 4_000,
              cached_tokens: 0,
              output_tokens: 20,
            },
          },
        ],
      }),
    );

    const byId = new Map(summary.turns.map((t) => [t.traceId, t]));
    // Wall prefillMs and rollup prefillTotalMs stay wall-clock (2000 each = 6000 total).
    expect(summary.rollup.wallTime.prefillTotalMs).toBe(6000);
    expect(byId.get('tr-own-col')).toMatchObject({ prefillMs: 2000, prefillTps: 10_000 });
    expect(byId.get('tr-legacy-detail-only')).toMatchObject({ prefillMs: 2000, prefillTps: 2_000 });
    expect(byId.get('tr-wall-fallback')).toMatchObject({ prefillMs: 2000, prefillTps: 2_000 });
  });
});
