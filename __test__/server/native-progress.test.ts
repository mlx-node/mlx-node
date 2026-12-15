import { describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import { RESIDENCY_DELTA_FIELDS } from '../../packages/server/src/metrics-trace.js';
import {
  expertsLiveOf,
  loadProgressOf,
  LOAD_RESIDENCY_FIELDS,
  pipelineStatsOf,
  readLoadProgress,
  readPipelineStats,
  readWarmupReport,
  residencySnapshotOf,
  warmupReportOf,
  type WarmupReport,
} from '../../packages/server/src/native-progress.js';

const REPORT: WarmupReport = {
  ms: 3_412.5,
  steps: 50,
  skipped: 2,
  reset: 0,
  pipelines: 212,
  compileMs: 74_900.25,
  peakBytes: 21_474_836_480,
};

describe('native load progress', () => {
  it('passes a whole report through and keeps steps done within the steps', () => {
    expect(loadProgressOf({ phase: 'kernels', steps: 50, stepsDone: 3 })).toEqual({
      phase: 'kernels',
      steps: 50,
      stepsDone: 3,
    });
    expect(loadProgressOf({ phase: 'weights', steps: 0, stepsDone: 0 })).toEqual({
      phase: 'weights',
      steps: 0,
      stepsDone: 0,
    });
    expect(loadProgressOf({ phase: 'kernels', steps: 50, stepsDone: 51 })).toEqual({
      phase: 'kernels',
      steps: 50,
      stepsDone: 50,
    });
  });

  it('reads a missing or broken field as not known, never as 0', () => {
    expect(loadProgressOf({ phase: 'kernels', steps: 50 })).toBeNull();
    expect(loadProgressOf({ phase: 'kernels', stepsDone: 3 })).toBeNull();
    expect(loadProgressOf({ phase: 'kernels', steps: 50, stepsDone: -1 })).toBeNull();
    expect(loadProgressOf({ phase: 'kernels', steps: 50, stepsDone: 1.5 })).toBeNull();
    expect(loadProgressOf({ phase: 'compile', steps: 50, stepsDone: 3 })).toBeNull();
    expect(loadProgressOf(null)).toBeNull();
    expect(loadProgressOf(undefined)).toBeNull();
  });

  it('a path no load reports, or an addon without the export, reads as null', () => {
    expect(readLoadProgress('/no/such/model/path')).toBeNull();
  });
});

describe('native pipeline counter', () => {
  it('passes a whole counter through; a missing field makes it not known', () => {
    const stats = { createdLoading: 212, createdServing: 3, loadingMs: 74_900.5, servingMs: 120 };
    expect(pipelineStatsOf(stats)).toEqual(stats);
    expect(pipelineStatsOf({ createdLoading: 212, createdServing: 3, loadingMs: 74_900.5 })).toBeNull();
    expect(pipelineStatsOf({ createdLoading: 212, loadingMs: 74_900.5, servingMs: 120 })).toBeNull();
    expect(pipelineStatsOf(null)).toBeNull();
  });

  it('reading the counter never throws, and an absent counter reads as null', () => {
    const stats = readPipelineStats();
    if (stats !== null) expect(pipelineStatsOf(stats)).toEqual(stats);
  });
});

describe('native warm-up report', () => {
  it('passes a whole report through', () => {
    expect(warmupReportOf({ ...REPORT })).toEqual(REPORT);
  });

  it.each(Object.keys(REPORT))('a report without %s is not known', (key) => {
    const partial: Record<string, unknown> = { ...REPORT };
    delete partial[key];
    expect(warmupReportOf(partial)).toBeNull();
  });

  it('reads the getter of a loaded model, as the addon class declares it', () => {
    class Loaded {
      get warmup(): WarmupReport | null {
        return { ...REPORT };
      }
    }
    class Flat {
      get warmup(): WarmupReport | null {
        return null;
      }
    }
    class Gone {
      get warmup(): WarmupReport | null {
        throw new Error('model was unloaded');
      }
    }
    expect(readWarmupReport(new Loaded())).toEqual(REPORT);
    expect(readWarmupReport(new Flat())).toBeNull();
    expect(readWarmupReport(new Gone())).toBeNull();
    expect(readWarmupReport({})).toBeNull();
    expect(readWarmupReport(null)).toBeNull();
  });
});

describe('residency snapshot', () => {
  const hy4Base = {
    residency: 'mmap',
    expertCacheSlots: 20_992,
    totalExpertSlots: 20_992,
    fixedBytes: 12_500_000_000,
    slotHits: 100,
    slotMisses: 0,
    checkpointBytesRead: 0,
    prefixPublished: 2,
    prefixRestored: 1,
  };

  it('validates Hy4-flash mmap, direct, and streamed snapshots without fabricating Qwen4Exp fields', () => {
    const mmap = residencySnapshotOf(hy4Base);
    expect(mmap).toEqual({
      residency: 'mmap',
      expertSlots: 20_992,
      expertCount: 20_992,
      load: { anonymousNeedBytes: 12_500_000_000 },
      counters: {
        slotHits: 100,
        slotMisses: 0,
        checkpointBytesRead: 0,
        prefixPublished: 2,
        prefixRestored: 1,
      },
    });
    expect(expertsLiveOf(mmap!)).toEqual({ inMemory: 20_992, total: 20_992, streaming: false });

    const direct = residencySnapshotOf({ ...hy4Base, residency: 'direct', fixedBytes: undefined });
    expect(direct?.load).toEqual({});
    expect(expertsLiveOf(direct!)).toEqual({ inMemory: 20_992, total: 20_992, streaming: false });

    const streamed = residencySnapshotOf({ ...hy4Base, residency: 'streamed', expertCacheSlots: 11_000 });
    expect(expertsLiveOf(streamed!)).toEqual({ inMemory: 11_000, total: 20_992, streaming: true });

    expect(residencySnapshotOf({ denseBytes: 1, bankSwitches: 2, inTurn: false })).toBeNull();
    expect(residencySnapshotOf({ ...hy4Base, residency: 'unknown' })).toBeNull();
    expect(residencySnapshotOf({ ...hy4Base, totalExpertSlots: 0 })).toBeNull();
  });

  it('captures extended Hy4-flash and DeepseekV41 residency snapshots', () => {
    const hy4Full = residencySnapshotOf({
      ...hy4Base,
      engramBytesRead: 65_536,
      bankSwitches: 3,
      prefixDiskDurable: 4,
      prefixDiskUnneeded: 1,
      prefixDiskRefused: 0,
      prefixDiskRestored: 2,
      prefixDiskDroppedChain: 0,
      prefixDiskStateBytesWritten: 4_096_000,
    });
    expect(hy4Full?.counters).toMatchObject({
      engramBytesRead: 65_536,
      bankSwitches: 3,
      prefixDiskDurable: 4,
      prefixDiskRestored: 2,
      prefixDiskStateBytesWritten: 4_096_000,
    });

    const deepseek = residencySnapshotOf({
      denseBytes: 10_000_000_000,
      fixedBytes: 14_000_000_000,
      expertCacheSlots: 128,
      bankResidentAfterTurnBytes: 2_000_000_000,
      bankSwitches: 5,
      inTurn: false,
    });
    expect(deepseek).toEqual({
      residency: 'streamed',
      expertSlots: 128,
      expertCount: 128,
      load: { anonymousNeedBytes: 14_000_000_000 },
      counters: { bankSwitches: 5 },
    });
    expect(expertsLiveOf(deepseek!)).toEqual({ inMemory: 128, total: 128, streaming: true });
  });

  it("keeps Qwen4Exp's native prefill chunk separate from the residency counters", () => {
    const qwen4: Record<string, unknown> = {
      residency: 'direct',
      partialExpertSlots: 256,
      expertCount: 256,
      prefillChunkTokens: 4096,
    };
    for (const key of LOAD_RESIDENCY_FIELDS) qwen4[key] = 0;
    for (const key of RESIDENCY_DELTA_FIELDS) qwen4[key] = 0;

    const snapshot = residencySnapshotOf(qwen4);
    expect(snapshot?.prefillChunkTokens).toBe(4096);
    expect(snapshot?.counters).not.toHaveProperty('prefillChunkTokens');

    const withoutChunk: Record<string, unknown> = { ...qwen4 };
    delete withoutChunk.prefillChunkTokens;
    expect(residencySnapshotOf(withoutChunk)?.prefillChunkTokens).toBeUndefined();
    expect(residencySnapshotOf({ ...qwen4, prefillChunkTokens: -1 })?.prefillChunkTokens).toBeUndefined();
  });

  it('treats the newer prefix* and wide multi-lane tree counters as optional for older native binaries', () => {
    const olderOptionalKeys = [
      'prefixStaleKvStates',
      'prefixStatesRamDropped',
      'prefixCacheEvictedBlocks',
      'prefixDiskReadBusy',
      'prefixDiskReadFailed',
      'treeMultiAccepted',
      'treeMultiWideCycles',
      'treeMultiWideNodes',
      'treeMultiWideVerifyMicros',
      'treeMultiWideAccepted',
    ] as const;

    const base: Record<string, unknown> = {
      residency: 'direct',
      partialExpertSlots: 256,
      expertCount: 256,
    };
    for (const key of LOAD_RESIDENCY_FIELDS) base[key] = 0;
    for (const key of RESIDENCY_DELTA_FIELDS) base[key] = 0;

    // Older native binary omits all 10 newer optional counters -> still succeeds.
    const older: Record<string, unknown> = { ...base };
    for (const key of olderOptionalKeys) delete older[key];
    const olderSnap = residencySnapshotOf(older);
    expect(olderSnap).not.toBeNull();
    expect(olderSnap?.residency).toBe('direct');
    for (const key of olderOptionalKeys) {
      expect(olderSnap?.counters).not.toHaveProperty(key);
    }

    // Newer native binary provides them -> validated and preserved.
    const newer: Record<string, unknown> = { ...older };
    olderOptionalKeys.forEach((key, i) => {
      newer[key] = i + 1;
    });
    const newerSnap = residencySnapshotOf(newer);
    expect(newerSnap).not.toBeNull();
    olderOptionalKeys.forEach((key, i) => {
      expect(newerSnap?.counters[key]).toBe(i + 1);
    });

    // Invalid value on any present optional key rejects the snapshot.
    for (const key of olderOptionalKeys) {
      expect(residencySnapshotOf({ ...newer, [key]: -1 })).toBeNull();
      expect(residencySnapshotOf({ ...newer, [key]: 'bad' })).toBeNull();
    }
  });
});
