/**
 * The native load, warm-up and turn-phase reports the server reads. Every
 * reader returns null (or leaves a field out) when a report is missing or
 * malformed, never 0 and never an error.
 */

import * as core from '@mlx-node/core';
import type {
  ChatStreamProgress,
  LoadProgress,
  PipelineStats,
  Qwen4ExpResidencyInfo,
  WarmupReport,
} from '@mlx-node/core';

import { type ExpertResidency, type ResidencyDeltaField } from './metrics-trace.js';

export type { LoadProgress, PipelineStats, WarmupReport };

/** The residency facts of a load, fixed when the load chose where the experts live. */
export const LOAD_RESIDENCY_FIELDS = [
  'bankBudgetBytes',
  'liveNonReclaimableBytes',
  'anonymousNeedBytes',
  'hostWiredBytes',
  'hostCompressorBytes',
  'hostAnonymousBytes',
  'hostPurgeableBytes',
  'selfMlxBytes',
] as const satisfies readonly (keyof Qwen4ExpResidencyInfo)[];

export type LoadResidencyField = (typeof LOAD_RESIDENCY_FIELDS)[number];

/** A validated `residencyInfo()`: the closed enum, the slot counts, and every number the records read. */
export interface ResidencySnapshot {
  residency: ExpertResidency;
  /** Slots per layer, or the expert count on a direct store (total slots across layers for Hy4-flash). */
  expertSlots: number;
  expertCount: number;
  load: Partial<Record<LoadResidencyField, number>>;
  counters: Partial<Record<ResidencyDeltaField, number>>;
  /** Rows of one native prefill chunk, when the model reports it (Qwen4Exp); not the server's paged tuning. */
  prefillChunkTokens?: number;
}

/** What the heartbeat says about a model's experts. */
export interface ExpertsLive {
  inMemory: number;
  total: number;
  streaming: boolean;
}

/** Every phase a native turn reports. */
export type TurnPhase = ChatStreamProgress['phase'];

/**
 * A native progress snapshot. `waitMs` runs from creation to pickup;
 * `slotMs` and `prepareMs` are absent before pickup. An older addon sends
 * none of the three, so `waitMs` is optional here.
 */
export interface TurnProgressSnapshot extends Omit<ChatStreamProgress, 'waitMs'> {
  waitMs?: number;
}

type Obj = Record<string, unknown>;

function isObj(value: unknown): value is Obj {
  return typeof value === 'object' && value !== null;
}

function count(value: unknown): number | null {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : null;
}

function ms(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

/** A validated load progress, or null. */
export function loadProgressOf(value: unknown): LoadProgress | null {
  if (!isObj(value)) return null;
  const phase = value.phase === 'weights' || value.phase === 'kernels' ? value.phase : null;
  const steps = count(value.steps);
  const stepsDone = count(value.stepsDone);
  if (phase === null || steps === null || stepsDone === null) return null;
  return { phase, steps, stepsDone: Math.min(stepsDone, steps) };
}

/** A validated pipeline counter, or null. */
export function pipelineStatsOf(value: unknown): PipelineStats | null {
  if (!isObj(value)) return null;
  const createdLoading = count(value.createdLoading);
  const createdServing = count(value.createdServing);
  const loadingMs = ms(value.loadingMs);
  const servingMs = ms(value.servingMs);
  if (createdLoading === null || createdServing === null || loadingMs === null || servingMs === null) return null;
  return { createdLoading, createdServing, loadingMs, servingMs };
}

/** A validated warm-up report, or null. */
export function warmupReportOf(value: unknown): WarmupReport | null {
  if (!isObj(value)) return null;
  const report = {
    ms: ms(value.ms),
    steps: count(value.steps),
    skipped: count(value.skipped),
    reset: count(value.reset),
    pipelines: count(value.pipelines),
    compileMs: ms(value.compileMs),
    peakBytes: count(value.peakBytes),
  };
  for (const field of Object.values(report)) if (field === null) return null;
  return report as WarmupReport;
}

/** The native load progress of `path`; null when no load reports. */
export function readLoadProgress(path: string): LoadProgress | null {
  try {
    return loadProgressOf(core.loadProgress(path));
  } catch {
    return null;
  }
}

/** The process-wide pipeline counter; null while it is off or dead. */
export function readPipelineStats(): PipelineStats | null {
  try {
    return pipelineStatsOf(core.pipelineStats());
  } catch {
    return null;
  }
}

function nonNegative(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

const QWEN4_EXP_RESIDENCIES = ['direct', 'host-gate', 'store-plan', 'rows'] as const;
const QWEN4_EXP_CORE_DELTA_FIELDS = [
  'slotHits',
  'slotMisses',
  'checkpointBytesRead',
  'decodedRowLookups',
  'decodedRowMisses',
  'routeTries',
  'routeMissTokens',
  'routeReplays',
  'replayedLayers',
  'hostTailLayers',
  'routeGuardTrips',
  'fillCalls',
  'fillMicros',
  'fillReadBytes',
  'groupPasses',
  'groupWindows',
  'prefillFillCalls',
  'prefillFillMicros',
  'prefillFillReadBytes',
  'prefillSlotMisses',
  'prefillCheckpointBytesRead',
  'prefillRouteReplays',
  'prefixPublished',
  'prefixRestored',
  'prefixRefusedRoom',
  'prefixRefusedLive',
  'prefixRefusedRegister',
  'prefixRefusedOffGrid',
  'prefixRefusedDraft',
  'prefixSkippedReuseOff',
  'prefixSkippedNoPoints',
  'prefixMissedReplay',
  'prefixDroppedKv',
  'prefixDroppedMemory',
  'residencyPromotions',
  'residencyPromotionRefusals',
  'draftOneRowCycles',
  'laneSteps',
] as const satisfies readonly ResidencyDeltaField[];
const QWEN4_EXP_OPTIONAL_DELTA_FIELDS = [
  'prefetchedRows',
  'lateRows',
  'decodedRowEvictions',
  'decodedRowEvictedBytes',
  'prefixStaleKvStates',
  'prefixStatesRamDropped',
  'prefixCacheEvictedBlocks',
  'prefixDiskReadBusy',
  'prefixDiskReadFailed',
  'prefixDiskDurable',
  'prefixDiskUnneeded',
  'prefixDiskRefused',
  'prefixDiskRestored',
  'prefixDiskDroppedChain',
  'prefixDiskStateBytesWritten',
  'treeSoloCycles',
  'treeSoloNodes',
  'treeSoloProposeMicros',
  'treeSoloVerifyMicros',
  'treeSoloVerifyForwardMicros',
  'treeSoloVerifyEvalMicros',
  'treeSoloCommitMicros',
  'treeMultiCycles',
  'treeMultiLanes',
  'treeMultiNodes',
  'treeMultiProposeMicros',
  'treeMultiVerifyMicros',
  'treeMultiCommitMicros',
  'treeMultiAccepted',
  'treeCommitWaitCalls',
  'treeCommitWaitMicros',
  'treePleCalls',
  'treePleMicros',
  'treeMulti2Cycles',
  'treeMulti2Nodes',
  'treeMulti2VerifyMicros',
  'treeMulti2Accepted',
  'treeMulti3Cycles',
  'treeMulti3Nodes',
  'treeMulti3VerifyMicros',
  'treeMulti3Accepted',
  'treeMulti4Cycles',
  'treeMulti4Nodes',
  'treeMulti4VerifyMicros',
  'treeMulti4Accepted',
  'treeMultiWideCycles',
  'treeMultiWideNodes',
  'treeMultiWideVerifyMicros',
  'treeMultiWideAccepted',
  'treeMultiVerifyForwardMicros',
  'treeMultiVerifyEvalMicros',
] as const satisfies readonly ResidencyDeltaField[];
const HY4_FLASH_RESIDENCIES = ['mmap', 'direct', 'streamed'] as const;
const HY4_FLASH_CORE_DELTA_FIELDS = [
  'slotHits',
  'slotMisses',
  'checkpointBytesRead',
  'prefixPublished',
  'prefixRestored',
] as const satisfies readonly ResidencyDeltaField[];
const HY4_FLASH_OPTIONAL_DELTA_FIELDS = [
  'engramBytesRead',
  'bankSwitches',
  'prefixDiskDurable',
  'prefixDiskUnneeded',
  'prefixDiskRefused',
  'prefixDiskRestored',
  'prefixDiskDroppedChain',
  'prefixDiskStateBytesWritten',
] as const satisfies readonly ResidencyDeltaField[];

function matchResidency<T extends ExpertResidency>(value: unknown, allowed: readonly T[]): T | null {
  for (const kind of allowed) if (kind === value) return kind;
  return null;
}

/**
 * A validated residency report, or null. Supports `Qwen4ExpResidencyInfo`,
 * `HyV4FlashResidencyInfo`, and `DeepseekV41ResidencyInfo`.
 */
export function residencySnapshotOf(value: unknown): ResidencySnapshot | null {
  if (!isObj(value)) return null;

  // Qwen4Exp shape: every load and core counter field must be present and valid; newer optional counters validated when present.
  const partialSlots = count(value.partialExpertSlots);
  if (partialSlots !== null) {
    const residency = matchResidency(value.residency, QWEN4_EXP_RESIDENCIES);
    const expertCount = count(value.expertCount);
    if (residency === null || expertCount === null || expertCount === 0) return null;
    const load: Partial<Record<LoadResidencyField, number>> = {};
    for (const key of LOAD_RESIDENCY_FIELDS) {
      const field = nonNegative(value[key]);
      if (field === null) return null;
      load[key] = field;
    }
    const counters: Partial<Record<ResidencyDeltaField, number>> = {};
    for (const key of QWEN4_EXP_CORE_DELTA_FIELDS) {
      const field = nonNegative(value[key]);
      if (field === null) return null;
      counters[key] = field;
    }
    for (const key of QWEN4_EXP_OPTIONAL_DELTA_FIELDS) {
      if (value[key] === undefined) continue;
      const field = nonNegative(value[key]);
      if (field === null) return null;
      counters[key] = field;
    }
    const prefillChunkTokens =
      value.prefillChunkTokens === undefined ? undefined : (count(value.prefillChunkTokens) ?? undefined);
    return {
      residency,
      expertSlots: partialSlots,
      expertCount,
      load,
      counters,
      ...(prefillChunkTokens === undefined ? {} : { prefillChunkTokens }),
    };
  }

  // Hy4-flash shape: `residency`, `expertCacheSlots`, `totalExpertSlots`, and its shared + extended counters.
  const hy4Slots = count(value.expertCacheSlots);
  if (hy4Slots !== null && value.totalExpertSlots !== undefined) {
    const residency = matchResidency(value.residency, HY4_FLASH_RESIDENCIES);
    const expertCount = count(value.totalExpertSlots);
    if (residency === null || expertCount === null || expertCount === 0) return null;
    const load: Partial<Record<LoadResidencyField, number>> = {};
    if (value.fixedBytes !== undefined && value.fixedBytes !== null) {
      const fixed = nonNegative(value.fixedBytes);
      if (fixed === null) return null;
      load.anonymousNeedBytes = fixed;
    }
    const counters: Partial<Record<ResidencyDeltaField, number>> = {};
    for (const key of HY4_FLASH_CORE_DELTA_FIELDS) {
      const field = nonNegative(value[key]);
      if (field === null) return null;
      counters[key] = field;
    }
    for (const key of HY4_FLASH_OPTIONAL_DELTA_FIELDS) {
      if (value[key] === undefined) continue;
      const field = nonNegative(value[key]);
      if (field === null) return null;
      counters[key] = field;
    }
    return { residency, expertSlots: hy4Slots, expertCount, load, counters };
  }

  // DeepSeek V4.1 shape: `denseBytes`, `bankResidentAfterTurnBytes`, `bankSwitches`, `inTurn`, and optional cache/fixed fields.
  if (
    value.bankResidentAfterTurnBytes !== undefined &&
    typeof value.inTurn === 'boolean' &&
    nonNegative(value.denseBytes) !== null &&
    nonNegative(value.bankResidentAfterTurnBytes) !== null
  ) {
    const bankSwitches = count(value.bankSwitches);
    if (bankSwitches === null) return null;
    let expertSlots = 0;
    if (value.expertCacheSlots !== undefined && value.expertCacheSlots !== null) {
      const slots = count(value.expertCacheSlots);
      if (slots === null) return null;
      expertSlots = slots;
    }
    const load: Partial<Record<LoadResidencyField, number>> = {};
    if (value.fixedBytes !== undefined && value.fixedBytes !== null) {
      const fixed = nonNegative(value.fixedBytes);
      if (fixed === null) return null;
      load.anonymousNeedBytes = fixed;
    }
    return {
      residency: 'streamed',
      expertSlots,
      expertCount: expertSlots,
      load,
      counters: { bankSwitches },
    };
  }

  return null;
}

/** The `residencyInfo()` of a loaded model; null for a model without one or with another shape. */
export function readResidency(model: unknown): ResidencySnapshot | null {
  try {
    if (!isObj(model)) return null;
    const read = model.residencyInfo;
    return typeof read === 'function' ? residencySnapshotOf(read.call(model)) : null;
  } catch {
    return null;
  }
}

/** The heartbeat's experts line of a residency report. */
export function expertsLiveOf(snapshot: ResidencySnapshot): ExpertsLive {
  return {
    inMemory: Math.min(snapshot.expertSlots, snapshot.expertCount),
    total: snapshot.expertCount,
    streaming: snapshot.residency !== 'direct' && snapshot.residency !== 'mmap',
  };
}

/** The `warmup` getter of a loaded model; null for a model without one or a load that ran none. */
export function readWarmupReport(model: unknown): WarmupReport | null {
  try {
    return isObj(model) ? warmupReportOf(model.warmup) : null;
  } catch {
    return null;
  }
}
