/**
 * `MetricsTrace` — always-on per-turn inference telemetry, appended as JSON
 * Lines to `$HOME/.mlx-node/metrics/traces/<YYYY-MM-DD>-<pid>.jsonl`.
 *
 * This is the durable sink behind the dashboard's `traces` table
 * (`packages/dashboard/src/ingest/traces.ts`). One record is written per
 * dispatched inference turn (ok, error or cancelled) by the inference process —
 * via the {@link ./turn-trace.ts} model wrapper, so every client of the
 * `/v1/responses` and `/v1/messages` endpoints lands in the same stream.
 *
 * Contract:
 *   - Default-on; the `MLX_AGENT_METRICS` env var set to `0` / `false` / `off`
 *     (case-insensitive) is the only kill switch. The name predates the
 *     serve-path writer (it gated the retired in-agent producer); it is kept
 *     so existing operator configs keep disabling telemetry.
 *   - `record()` NEVER throws: every field is allowlisted (no free text ever
 *     lands on disk) and all fs work is wrapped — telemetry must never break
 *     an inference turn.
 */

import { appendFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';

import type { DeepseekV41ResidencyInfo, HyV4FlashResidencyInfo, Qwen4ExpResidencyInfo } from '@mlx-node/core';

import { resolveMlxNodeHome } from './host/paths.js';

/** Directory holding this process's `<YYYY-MM-DD>-<pid>.jsonl` trace files. */
export function metricsTraceDir(): string {
  return join(resolveMlxNodeHome(), 'metrics', 'traces');
}

/**
 * Per-turn delta of every COUNTER on the native `ColdCacheStats` — the paged
 * K/V block traffic. One entry per native counter field, named
 * `cold` + PascalCase(nativeKey); the three non-counter fields (`enabled`,
 * `root`, `quotaBytes`) describe the tier's identity rather than a turn and are
 * carried separately as {@link MetricsTraceRecord.coldEnabled} /
 * {@link MetricsTraceRecord.coldRoot}.
 *
 * This is the TS half of a cross-language invariant.
 * `__test__/server/cold-counter-fields.test.ts` derives the same names from
 * `coldCacheStats()` at runtime and demands an exact match, so a counter added
 * natively but not here — or, the failure this list exists for, one quietly
 * dropped from here — is a red test rather than an empty dashboard column.
 */
export const COLD_COUNTER_FIELDS = [
  'coldHits',
  'coldMisses',
  'coldEnqueued',
  'coldQueueDrops',
  'coldBytesWritten',
  'coldBytesRestored',
  'coldEvictions',
  'coldCorruptions',
  'coldWriteErrors',
  'coldRestoreDeclines',
] as const;

/**
 * Per-turn delta of every counter on the native `ColdSidecarStats` — the
 * recurrent / sliding-window state that lives OUTSIDE the paged pool. Named
 * `coldSidecar` + PascalCase(nativeKey).
 *
 * Deliberately a second, differently-prefixed list rather than a merge: both
 * native structs carry `enqueued` and `queueDrops`, and they count different
 * objects (blocks vs sidecars). Flattening them into one namespace would make
 * two unrelated numbers collide on one column.
 */
export const COLD_SIDECAR_FIELDS = [
  'coldSidecarCaptureReached',
  'coldSidecarChainEmpty',
  'coldSidecarBoundarySkips',
  'coldSidecarAlreadyPersisted',
  'coldSidecarEnqueued',
  'coldSidecarQueueDrops',
  'coldSidecarInstalled',
] as const;

/** Every cold-tier per-turn delta field, in native-struct order. */
export const COLD_DELTA_FIELDS = [...COLD_COUNTER_FIELDS, ...COLD_SIDECAR_FIELDS] as const;

/** A key of {@link COLD_DELTA_FIELDS}; every one is an optional `number`. */
export type ColdDeltaField = (typeof COLD_DELTA_FIELDS)[number];

/**
 * The cumulative `residencyInfo()` counters of an SSD-streaming model that a turn row carries as per-turn deltas,
 * under the native names. `routeReplays` counts replay passes (one decode token can run several) plus prefill
 * window replays; `routeMissTokens` counts the decode tokens that missed. The `prefix*` keys are the stored
 * prefix states: published, resumed from, each reason a point was not published (`prefixRefused*` count points,
 * `prefixSkipped*` and `prefixMissedReplay` count turns) and the states dropped. `residencyPromotions` counts a
 * host-gate partial store moving up to whole banks after a turn; `residencyPromotionRefusals` counts such a move the
 * gate admitted but the host could not take before any bank dropped. `draftOneRowCycles` counts drafted cycles at one
 * row (the draft proposed, the verify took the anchor alone), which `mtpCycles` leaves out. `laneSteps` counts decode
 * steps that ran the rows of 2-4 scheduled turns in one pass. A model without `residencyInfo()` writes none of them.
 * A row's delta is the model-wide advance since the previous row: with turns that overlap it can hold another turn's
 * counts, and the rows still sum to the counters.
 */
export const RESIDENCY_DELTA_FIELDS = [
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
  'prefixStaleKvStates',
  'prefixStatesRamDropped',
  'prefixCacheEvictedBlocks',
  'prefixDiskReadBusy',
  'prefixDiskReadFailed',
  'residencyPromotions',
  'residencyPromotionRefusals',
  'draftOneRowCycles',
  'laneSteps',
  'prefetchedRows',
  'lateRows',
  'decodedRowEvictions',
  'decodedRowEvictedBytes',
  'prefixDiskDurable',
  'prefixDiskUnneeded',
  'prefixDiskRefused',
  'prefixDiskRestored',
  'prefixDiskDroppedChain',
  'prefixDiskStateBytesWritten',
  'engramBytesRead',
  'bankSwitches',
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
] as const satisfies readonly (
  | keyof Qwen4ExpResidencyInfo
  | keyof HyV4FlashResidencyInfo
  | keyof DeepseekV41ResidencyInfo
)[];

/** A key of {@link RESIDENCY_DELTA_FIELDS}; every one is an optional `number`. */
export type ResidencyDeltaField = (typeof RESIDENCY_DELTA_FIELDS)[number];

/** Where a model's routed experts live (`residencyInfo().residency`). */
export type ExpertResidency = Qwen4ExpResidencyInfo['residency'] | 'mmap' | 'streamed';

export const EXPERT_RESIDENCIES = [
  'direct',
  'host-gate',
  'store-plan',
  'rows',
  'mmap',
  'streamed',
] as const satisfies readonly ExpertResidency[];

export type TurnOutcome = 'ok' | 'error' | 'cancelled';
export type TurnErrorKind = 'finish_error' | 'exception';
export type TurnFailPhase = 'queued' | 'slot' | 'prepare' | 'prefill' | 'decode';
export type TurnSlotReason = 'exclusive' | 'coalesce' | 'prefill_order' | 'memory' | 'lane';
export type TurnEndpoint = 'messages' | 'responses' | 'systemone' | 'other';
export type TurnDispatch = 'start' | 'continue' | 'continue_tool';
/** Where a turn's thinking budget came from: the request, or the server's option. */
export type TurnBudgetFrom = 'request' | 'server';
/** How a thought ended (native `reasoningClose`). */
export type TurnReasoningClose = 'model' | 'budget' | 'cycle' | 'open';
/** Splash `/status` `disk.mode` of the SSD state tier. */
export type StateTierMode = 'persistent' | 'temp' | 'off';
/** What an agent call was: a main turn, a compaction, or any other call of the session. */
export type ClientCall = 'turn' | 'compact' | 'side';
/** Where a reused prompt prefix came from. */
export type PrefixMatchSource = 'warm_live' | 'ram_state' | 'ssd_state' | 'cold_cache' | 'none';
/** Whether this turn's prompt diverged from the previous turn of the same session. */
export type PrefixPromptDiverged = 'none' | 'tools' | 'message';

export const TURN_OUTCOMES: readonly TurnOutcome[] = ['ok', 'error', 'cancelled'];
export const TURN_ERROR_KINDS: readonly TurnErrorKind[] = ['finish_error', 'exception'];
/** The phases of a running native turn, in order; `done` is left out. */
export const TURN_FAIL_PHASES: readonly TurnFailPhase[] = ['queued', 'slot', 'prepare', 'prefill', 'decode'];
export const TURN_SLOT_REASONS: readonly TurnSlotReason[] = [
  'exclusive',
  'coalesce',
  'prefill_order',
  'memory',
  'lane',
];
export const TURN_ENDPOINTS: readonly TurnEndpoint[] = ['messages', 'responses', 'systemone', 'other'];
export const TURN_DISPATCHES: readonly TurnDispatch[] = ['start', 'continue', 'continue_tool'];
export const TURN_BUDGET_FROM: readonly TurnBudgetFrom[] = ['request', 'server'];
export const TURN_REASONING_CLOSES: readonly TurnReasoningClose[] = ['model', 'budget', 'cycle', 'open'];
export const STATE_TIER_MODES: readonly StateTierMode[] = ['persistent', 'temp', 'off'];
export const CLIENT_CALLS: readonly ClientCall[] = ['turn', 'compact', 'side'];
export const PREFIX_MATCH_SOURCES: readonly PrefixMatchSource[] = [
  'warm_live',
  'ram_state',
  'ssd_state',
  'cold_cache',
  'none',
];
export const PREFIX_PROMPT_DIVERGED: readonly PrefixPromptDiverged[] = ['none', 'tools', 'message'];

/** Most MTP draft positions a record carries. */
export const MTP_ACCEPT_BY_POS_MAX = 16;
/** Most decode profile phases carried on a perf-metrics turn record. */
export const PROFILE_PHASES_MAX = 64;
/** Most ITL stalls (>500ms) carried on a perf-metrics turn record. */
export const ITL_TOP_STALLS_MAX = 8;

/** Compact allowlisted inference settings effective for a turn (never paths or secrets). */
export interface TurnConfigRecord {
  kvFormat?: 'fp8' | 'int8' | 'bf16';
  kvQuant?: 'fp8_e4m3_ue8m0' | 'symmetric_int8' | 'none';
  paged?: boolean;
  pagedPrefillChunk?: number;
  pagedPrefillEvalInterval?: number;
  pagedDecodeCacheClearInterval?: number;
  /** Qwen4Exp's native prefill chunk rows; separate from the server's paged tuning above. */
  nativePrefillChunk?: number;
  maxConcurrent?: number;
  modelVariant?: string;
  modelFormat?: 'gguf' | 'mlx';
  enableMtp?: boolean;
  mtpDepth?: number;
  mtpAdaptiveDepth?: boolean;
  reuseCache?: boolean;
  reasoningEffort?: string;
  temperature?: number;
  topP?: number;
  topK?: number;
}

export interface ItlStallRecord {
  tokenIndex: number;
  ms: number;
  offsetMs?: number;
}

export interface ItlStatsRecord {
  samples: number;
  mean: number;
  p50: number;
  p95: number;
  p99: number;
  max: number;
  stallsOver500Ms: number;
  topStalls?: ItlStallRecord[];
}

export interface TurnTtftPartsRecord {
  ownPrefill: number;
  claimWait: number;
  decode: number;
  otherPrefill: number;
}

export interface TurnDecodeGapCausesRecord {
  prefillUnit: number;
  claimWait: number;
  ssdRead: number;
  poolRelease: number;
  replan: number;
  other: number;
  prefillMs: number;
}

/** Paged-KV pool-grow timing attributed to a turn. */
export interface TurnPoolGrowRecord {
  count: number;
  totalMs: number;
  drainMs: number;
  growMs: number;
  allocMs: number;
  copyMs: number;
  syncMs: number;
  oomRetries: number;
}

export interface ProfilePhaseRecord {
  name: string;
  totalMs: number;
  avgUsPerToken?: number;
  count: number;
}

export interface TurnMemRecord {
  physFootprint?: number;
  peakPhysFootprint?: number;
  swapUsed?: number;
  diskReadBytesDelta?: number;
  memorystatusLevel?: number;
}

export interface TurnGovDeltaRecord {
  replans: number;
  resourceSuspensions: number;
  resourceTimeouts: number;
  deniedReservations: number;
  metalOutOfMemory: number;
  publicationsRefused: number;
}

/** The kinds of a prompt's tokens, as native counts them at the render. */
export const PROMPT_PART_KEYS = [
  'system',
  'tools',
  'user',
  'thinking',
  'text',
  'toolCalls',
  'toolResults',
  'images',
] as const;

/** A prompt's tokens by kind; the kinds sum to the row's `promptTokens`. */
export type PromptPartsRecord = Record<(typeof PROMPT_PART_KEYS)[number], number>;

/**
 * One dispatched turn's telemetry. Every field is a number, a closed enum, or
 * an identifier — never model output text, tool arguments, or prompt content.
 */
export interface MetricsTraceRecord
  extends Partial<Record<ColdDeltaField, number>>, Partial<Record<ResidencyDeltaField, number>> {
  v: 2;
  traceId: string;
  /** Write time = end of the dispatch (ms since epoch). */
  ts: number;
  pid: number;
  /** Process key (`<startedAt>-<pid>`) joining this turn to its runtime `proc` record. */
  procKey?: string;
  /** Turn start timestamp (ms since epoch): handler entry time when available, else dispatch start. */
  startTs?: number;
  /** First sampled token timestamp (ms since epoch), when first-token latency was measured. */
  firstTokenTs?: number;
  /** The turn's `ChatSession` cache-owner id (`ChatConfig.cacheOwnerId`). */
  sessionId?: string;
  /** The agent session the request named ({@link clientSessionId}); the Control Panel finds a conversation's rows by it. */
  clientSession?: string;
  /** Written with `clientSession`. */
  clientCall?: ClientCall;
  /** The agent's prompt index; `turn` calls only. */
  clientTurn?: number;

  /** Name the client asked for (may be an alias). */
  model: string;
  /** Checkpoint name the binding was first registered under. */
  modelId?: string;
  /** Family id from discovery, e.g. `qwen3_5`. */
  modelType?: string;

  outcome: TurnOutcome;
  /** Only when outcome is `error`. */
  errorKind?: TurnErrorKind;
  /** Short sanitized error tag on failed turns (allowlisted identifier <= 64 chars, never raw message text). */
  errorCode?: string;
  /** Only when outcome is not `ok` and a progress snapshot of the stream was readable. */
  failPhase?: TurnFailPhase;
  endpoint: TurnEndpoint;
  stream: boolean;
  dispatch: TurnDispatch;
  /** Sanitized native reason; `cancelled` for cancelled turns, `error` for errors. */
  finishReason: string;

  /** The wrapped dispatch call. */
  durationMs: number;
  /** Admission lane wait plus the coordinator's read wait behind a running load. */
  queueMs?: number;
  /** Time parked behind another request's model load. */
  loadWaitMs?: number;
  /** Time this request spent loading the model itself (it owned the load). */
  resolveMs?: number;
  /** Handler start → dispatch. Includes `queueMs`, `loadWaitMs` and `resolveMs`. */
  preDispatchMs?: number;
  /** The endpoint's full-history context preflight, outside `durationMs`. */
  preflightMs?: number;
  /** Handler entry → native dispatch, after subtracting `preDispatchMs`: preflight, priming and the session's own capacity render. */
  serverPrepMs?: number;
  /** Native: creation → model thread pickup. Part of `startToFirstTokenMs`; native `ttftMs` may or may not include it. Streamed turns of a native that reports it. */
  waitMs?: number;
  /** Native: scheduler wait for lanes or memory. Part of `startToFirstTokenMs`; not necessarily inside native `ttftMs`. */
  slotMs?: number;
  /** Native: why the turn waited in `slot` (when reported). */
  slotReason?: TurnSlotReason;
  /** Native: render, prefix match, cache restore and GDN replay before the prefill. Part of `startToFirstTokenMs`; native `ttftMs` starts at the native generation start. */
  prepareMs?: number;
  /** Native: setup time before prefill start when tracked separately from `prefillElapsedMs`. */
  setupMs?: number;
  /** Native: elapsed decode time from first token to end of turn. */
  decodeElapsedMs?: number;

  /** Always present when outcome is `ok`. Best effort otherwise. */
  promptTokens?: number;
  /** Native's count of the prompt by kind; ok rows of a counted render only. */
  promptParts?: PromptPartsRecord;
  cachedTokens?: number;
  outputTokens?: number;
  reasoningTokens?: number;
  /** Native: how the thought ended; absent when the turn did not start in thinking or the addon does not report it. */
  reasoningClose?: TurnReasoningClose;
  /** Native: thinking tokens when a cut began. */
  reasoningCutAt?: number;
  /** Native: period in tokens of the cycle the check saw. */
  reasoningCyclePeriod?: number;
  /** Native: close tokens after the thought ended. */
  reasoningStrayCloses?: number;
  /** The thinking budget sent to native, after the window scaled it. */
  thinkingBudget?: number;
  thinkingBudgetFrom?: TurnBudgetFrom;
  /** `true` when the cycle guard was sent; else absent. */
  thinkingGuard?: true;
  /** `maxNewTokens` sent to native. */
  outputCap?: number;
  /** Non-ok streams: prefill tokens materialized before the turn ended. */
  prefillDoneTokens?: number;
  /** Usable context of the loaded model, in tokens. */
  ctxWindow?: number;

  /**
   * Native's own generation-start → first token. Its origin depends on the
   * native path (a scheduled lane starts after admission); it is not request
   * start latency. Use `startToFirstTokenMs` for the request-visible value.
   */
  ttftMs?: number;
  /** Native: creation → first sampled token (native wait, slot, prepare and prefill). Streamed turns only. */
  nativeFirstTokenMs?: number;
  /** Handler entry → first sampled token: server pre-dispatch/prep plus native wait/slot/prepare/prefill. Streamed turns only; includes the admission wait that native `ttftMs` can omit. */
  startToFirstTokenMs?: number;
  /** Prefill window: `begin_prefill` to the first token sampled. Ok streamed turns that native measured only. */
  prefillMs?: number;
  /** Active GPU prefill duration from native `TurnProgress.prefillOwnMs` (excluding interleaved decode and host I/O wait). */
  prefillOwnMs?: number;
  /** Tokens that prefill window processed (cached prefix excluded); written with `prefillMs`, never alone. */
  prefillTokens?: number;
  /** Written only when > 0: native reports 0.0 for a rate it could not measure. */
  decodeTps?: number;

  /**
   * Speculative cycles that verified at least one proposal. A drafted cycle at one row (the anchor alone) is not
   * one of them: it is counted in `draftOneRowCycles`.
   */
  mtpCycles?: number;
  /** Committed tokens per cycle (drafts + 1). */
  mtpMeanAccepted?: number;
  /** Accepted draft tokens per cycle. */
  mtpMeanDrafts?: number;
  mtpMeanDepth?: number;
  /** Draft tokens proposed over all cycles. */
  mtpProposed?: number;
  /** Draft tokens accepted over all cycles. */
  mtpAcceptedDrafts?: number;
  /** Rows per verify (drafts + the anchor), the mean over the `mtpCycles` cycles. */
  mtpVerifyRows?: number;
  /** Acceptance rate per draft position, at most {@link MTP_ACCEPT_BY_POS_MAX} entries. */
  mtpAcceptByPos?: number[];

  toolCount: number;
  toolCallCount?: number;
  imageCount: number;

  /** Turns of this model in native flight when this one began, itself included. */
  concurrency: number;
  /** Highest value of the same count while this turn was live. */
  concurrencyPeak: number;

  /** MLX active bytes at turn end. */
  memActiveBytes?: number;
  /** MLX process high-water mark at turn end. Not a per-turn peak. */
  memPeakBytes?: number;
  /** MLX allocator cache bytes at turn end. */
  memCacheBytes?: number;
  /** Effective allowlisted inference settings for this turn. */
  turnConfig?: TurnConfigRecord;

  /**
   * GPU pipelines the process created while serving, between this turn's begin and end. Process-wide, so
   * overlapping turns share them. Absent when the native counter is off.
   */
  pipelinesCreated?: number;
  /** Time spent creating those pipelines. Written with `pipelinesCreated`. */
  pipelineCreateMs?: number;

  /** Cold-tier restore hits accrued this turn (synchronous counter — exact). */
  coldHits?: number;
  /** Cold-tier lookup misses accrued this turn (synchronous counter — exact). */
  coldMisses?: number;
  /**
   * Cold-tier bytes that LANDED this turn — credited natively only after the
   * payload sync, the commit rename and the directory fsync all succeeded, so
   * a write that failed contributes nothing here and one {@link
   * coldWriteErrors} instead.
   *
   * Advances on an async writer thread, so this delta is APPROXIMATE — it may
   * attribute a prior turn's flush to the turn that observes it, and a write
   * still in flight at the end of the turn lands in a later one. That is the
   * only sense in which it lags; it is never an enqueue-time estimate.
   */
  coldBytesWritten?: number;
  /** Cold-tier bytes read back on validated hits this turn (synchronous — exact). */
  coldBytesRestored?: number;
  /**
   * Canonical cold-cache root this turn's tier was operating in, as produced by
   * `canonicalCacheRoot` — the JOIN KEY the dashboard scopes its hit-rate and
   * trend to. Written ONLY when the tier was actually open; a turn that ran
   * with the tier off carries `coldEnabled: false` and NO root, and a record
   * written by a build that predates this field carries neither. Those two
   * states are deliberately distinguishable: the dashboard reports "recorded
   * before cache attribution existed" separately from "the tier was off".
   */
  coldRoot?: string;
  /** Whether the cold tier was open for this turn (`ColdCacheStats.enabled`). */
  coldEnabled?: boolean;
  /**
   * The SSD state tier's mode at the end of a qwen3_5 / qwen3_5_moe / qwen4_exp
   * / hy_v4_flash / inkling2 turn: their disk cache, which {@link coldEnabled} does not see. For
   * qwen4_exp, hy_v4_flash, and inkling2 the model's own `stateTierMode()`; for the others the most
   * lasting mode over the engine's loaded models
   * (`memoryGovernorStatus().dflash2States.disk`). Absent for every other family.
   */
  stateTier?: StateTierMode;
  /** Prefix-state publications refused by the memory governor this turn (per-turn delta; clamped to 0 on model unload). */
  statePublicationsRefused?: number;
  /** Prefix-state publications spilled directly to SSD this turn (per-turn delta; clamped to 0 on model unload). */
  stateDiskPublications?: number;
  /** Monotonic cumulative prefix-state publications refused by the memory governor across turns (never drops on model unload). */
  statePublicationsRefusedTotal?: number;
  /**
   * Cold-tier write-queue submissions accrued this turn. Incremented on the
   * calling thread, so this delta is EXACT.
   */
  coldEnqueued?: number;
  /**
   * Cold-tier writes REFUSED at admission this turn because the bounded queue
   * was full. Incremented on the calling thread, so this delta is EXACT.
   *
   * Now admission refusals only: the commit-rename-failure arm used to be
   * counted here too, which put one event under a name describing a different
   * cause. It is a {@link coldWriteErrors} instead, and the two are disjoint —
   * never sum them.
   */
  coldQueueDrops?: number;
  /**
   * Cold-tier objects evicted by quota enforcement this turn. Advances on the
   * background writer thread — APPROXIMATE, same caveat as `coldBytesWritten`.
   */
  coldEvictions?: number;
  /**
   * Cold-tier objects that failed validation on restore this turn. Incremented
   * on the calling thread, so this delta is EXACT. Always accompanied by a
   * miss, i.e. corruptions are a SUBSET of `coldMisses` — never add the two.
   */
  coldCorruptions?: number;
  /**
   * CUMULATIVE corruptions since the tier opened in this process, not a delta.
   * Carried because the acceptance bar is "corruptions must be 0" and a delta
   * alone cannot prove it: a turn that aborts or errors carries no cold
   * fields, so a corruption during it lands in no delta at all. The next
   * successful turn's absolute total still includes it, so `MAX(total) > 0`
   * over any window is the sound "did this ever happen" latch.
   */
  coldCorruptionsTotal?: number;
  /**
   * CUMULATIVE queue drops since the tier opened in this process, for the same
   * reason as {@link coldCorruptionsTotal}: an errored turn's dropped writes
   * would otherwise be invisible.
   */
  coldQueueDropsTotal?: number;
  /**
   * Cold-tier writes this turn that the queue ACCEPTED and that never reached
   * disk — a read-only, full or unmounted cache root, a quota the object
   * cannot fit, a failed rename, a failed fsync.
   *
   * The native writer is deliberately fail-open (a broken cache root must not
   * change a single emitted token) and it returns its error to nobody, so
   * before this counter existed the entire class was invisible: a turn against
   * an unwritable root reported `coldQueueDrops 0`, `coldCorruptions 0`, an
   * empty stderr and a clean exit. Advances on the background writer thread,
   * so APPROXIMATE per turn in the same way {@link coldBytesWritten} is —
   * non-zero over a window is the signal, not the exact attribution.
   */
  coldWriteErrors?: number;
  /**
   * Restores REFUSED this turn: the tier held candidate blocks and the walk
   * handed back none of them.
   *
   * Neither a hit nor a miss, because both of those count per-block lookups
   * and a refusal happens instead of one — which is why a refused restore
   * reported `coldHits 0, coldMisses 0`, exactly the row a turn that never
   * consulted the tier produces. Incremented on the calling thread, so EXACT.
   * The reason (`no_backed_boundary`, `parent_chain_unavailable`,
   * `restore_short_of_boundary`) and the block geometry go to the
   * `[MLX_TRACE] paged cold_restore_declined` line.
   */
  coldRestoreDeclines?: number;
  /**
   * CUMULATIVE write errors since the tier opened in this process, for the
   * same reason as {@link coldCorruptionsTotal} — and more sharply, since this
   * counter advances on the background writer: the error covering the last
   * turn before a crash reaches no delta at all.
   *
   * No such total exists for {@link coldRestoreDeclines} on purpose. A "did it
   * ever happen" latch is only meaningful for a counter whose healthy value is
   * zero; the first turn of any new prompt legitimately declines, so a latch
   * there would be pinned on from the first minute and mean nothing.
   */
  coldWriteErrorsTotal?: number;
  /**
   * Turns this turn's process spent reaching a family's sidecar capture. Every
   * other `coldSidecar*` counter is a sub-count of this one, so `0` here while
   * blocks were written means the finalize path never called the capture at
   * all — a different bug from a capture that ran and declined.
   */
  coldSidecarCaptureReached?: number;
  /**
   * Sidecar captures that found no whole persisted block to anchor recurrent
   * state under.
   */
  coldSidecarChainEmpty?: number;
  /**
   * Sidecar captures whose chain covered blocks but where no retained
   * checkpoint sat at or below its reach — the "ladder collapsed to its
   * deepest rung" signature.
   */
  coldSidecarBoundarySkips?: number;
  /**
   * Sidecar captures that selected a boundary already on disk. The STEADY
   * STATE of a repeated prompt, not a fault: without it a healthy run
   * (`coldSidecarEnqueued == 0` because the first turn already wrote it) is
   * indistinguishable from a broken one.
   */
  coldSidecarAlreadyPersisted?: number;
  /**
   * Sidecars handed to the writer queue this turn. A SUBSET of
   * {@link coldEnqueued}, which counts every object that took a queue slot —
   * so summing them double-counts each sidecar.
   */
  coldSidecarEnqueued?: number;
  /**
   * Sidecars the writer queue refused because it was full. Likewise a subset
   * of {@link coldQueueDrops}, not a separate population.
   */
  coldSidecarQueueDrops?: number;
  /**
   * Restored sidecars a family INSTALLED as its live per-turn state. The one
   * read-side sidecar counter, and the only thing that separates "restored and
   * used" from "restored, then silently re-derived by a full O(prefix) replay":
   * the replay produces correct state, so `cachedTokens`, `coldHits`,
   * `coldCorruptions` and the output text are all identical either way.
   */
  coldSidecarInstalled?: number;
  /**
   * Where the model's routed experts lived at the end of the turn, and the slots per layer (the expert count on a
   * direct store). Written with the {@link RESIDENCY_DELTA_FIELDS} deltas, by models with `residencyInfo()` only.
   */
  expertResidency?: ExpertResidency;
  expertSlots?: number;

  /** Present (`true`) only when opt-in `/perf-metrics on` profiling was active for this turn. */
  perfMetrics?: true;
  /** Per-turn inter-token latency summary and stalls. */
  itlMs?: ItlStatsRecord;
  /** Per-turn scheduler TTFT attribution (ms). */
  ttftPartsMs?: TurnTtftPartsRecord;
  /** Per-turn scheduler decode-gap cause counters. */
  decodeGapCauses?: TurnDecodeGapCausesRecord;
  /**
   * Per-turn paged-KV pool-grow timing. Counts the successful grows recorded
   * between this turn's admission baseline and its finish. Counters are per
   * adapter: a concurrent lane that grows through the same adapter is included;
   * a grow through another adapter sharing the pool is not.
   */
  poolGrow?: TurnPoolGrowRecord;
  /** Opt-in (`/perf-metrics on`): native decode phase profile breakdown (capped at 64 entries). */
  profilePhases?: ProfilePhaseRecord[];
  /** OS process memory snapshot and disk-read delta for this turn. */
  turnMem?: TurnMemRecord;
  /** Per-turn delta of key process memory-governor counters. */
  turnGovDelta?: TurnGovDeltaRecord;
  /** Where the reused prompt prefix came from (`warm_live`, `ram_state`, `ssd_state`, `cold_cache`, `none`). */
  prefixMatchSource?: PrefixMatchSource;
  /** Whether the start prompt diverged from the prior turn of the same session (`none`, `tools`, `message`). */
  prefixPromptDiverged?: PrefixPromptDiverged;
  /** First diverging message index (written only when `prefixPromptDiverged === 'message'`). */
  prefixDivergeMsgIndex?: number;
  /**
   * Prefix-reuse diagnostics for the same client session and call kind. They
   * compare this turn's prompt with the previous successful turn's prompt,
   * which is the window where an idle session's cached prefix can disappear
   * under pressure from other turns.
   */
  prevPromptTokens?: number;
  prevCachedTokens?: number;
  /** Milliseconds from the previous successful turn's end to this turn's start. */
  prevTurnGapMs?: number;
  /**
   * `min(prevPromptTokens, promptTokens) - cachedTokens` (clamped at 0), the
   * part of the previous prompt this turn could not reuse. Small residuals can
   * be the template's generation opener; a large value is a prefix-cache miss
   * or a rewritten conversation.
   */
  prefixReuseLostTokens?: number;
}

export type MetricsTraceInput = Omit<MetricsTraceRecord, 'v' | 'pid'>;

export function metricsEnvDisabled(): boolean {
  const raw = process.env.MLX_AGENT_METRICS;
  if (raw === undefined) return false;
  const normalized = raw.trim().toLowerCase();
  return normalized === '0' || normalized === 'false' || normalized === 'off';
}

/** A finite number, or `undefined` if the value is absent / non-finite. */
function finite(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

/** A finite number ≥ 0, or `undefined`. */
function nonNeg(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined;
}

/** A finite number > 0, or `undefined`. */
function positive(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined;
}

export function nonNegInt(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : undefined;
}

export function enumOf<T extends string>(value: unknown, allowed: readonly T[]): T | undefined {
  if (typeof value !== 'string') return undefined;
  for (const candidate of allowed) {
    if (candidate === value) return candidate;
  }
  return undefined;
}

const SAFE_REASON_MAX = 32;
const SAFE_ERROR_CODE_MAX = 64;
const SAFE_IDENT_MAX = 64;

/** `value` when it is 1–32 chars of `a-z`, `0-9`, `_`; otherwise `'other'`. */
export function safeReason(value: unknown): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > SAFE_REASON_MAX) return 'other';
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const lower = c >= 97 && c <= 122;
    const digit = c >= 48 && c <= 57;
    if (!lower && !digit && c !== 95) return 'other';
  }
  return value;
}

/** `value` when it is 1–64 chars of `[0-9A-Za-z_.-]`; otherwise `undefined`. */
export function safeErrorCode(value: unknown): string | undefined {
  if (typeof value !== 'string' || value.length === 0 || value.length > SAFE_ERROR_CODE_MAX) return undefined;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const digit = c >= 48 && c <= 57;
    const upper = c >= 65 && c <= 90;
    const lower = c >= 97 && c <= 122;
    if (!digit && !upper && !lower && c !== 95 && c !== 46 && c !== 45) return undefined;
  }
  return value;
}

/** `value` when it is 1–64 chars of `[0-9A-Za-z_.:+-]` (no whitespace or path separators). */
function safeIdentifier(value: unknown, maxLen = SAFE_IDENT_MAX): string | undefined {
  if (typeof value !== 'string' || value.length === 0 || value.length > maxLen) return undefined;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const digit = c >= 48 && c <= 57;
    const upper = c >= 65 && c <= 90;
    const lower = c >= 97 && c <= 122;
    if (!digit && !upper && !lower && c !== 95 && c !== 46 && c !== 58 && c !== 43 && c !== 45) return undefined;
  }
  return value;
}

const KV_FORMATS = ['fp8', 'int8', 'bf16'] as const;
const KV_QUANTS = ['fp8_e4m3_ue8m0', 'symmetric_int8', 'none'] as const;
const MODEL_FORMATS = ['gguf', 'mlx'] as const;
const REASONING_EFFORTS = ['none', 'off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const;

function turnConfigOf(value: unknown): TurnConfigRecord | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined;
  const src = value as Record<string, unknown>;
  const out: TurnConfigRecord = {};
  let hasAny = false;
  const kvFormat = enumOf(src.kvFormat, KV_FORMATS);
  if (kvFormat !== undefined) {
    out.kvFormat = kvFormat;
    hasAny = true;
  }
  const kvQuant = enumOf(src.kvQuant, KV_QUANTS);
  if (kvQuant !== undefined) {
    out.kvQuant = kvQuant;
    hasAny = true;
  }
  if (typeof src.paged === 'boolean') {
    out.paged = src.paged;
    hasAny = true;
  }
  for (const key of [
    'pagedPrefillChunk',
    'pagedPrefillEvalInterval',
    'pagedDecodeCacheClearInterval',
    'nativePrefillChunk',
    'maxConcurrent',
    'mtpDepth',
    'topK',
  ] as const) {
    const n = nonNegInt(src[key]);
    if (n !== undefined) {
      out[key] = n;
      hasAny = true;
    }
  }
  const modelVariant = safeIdentifier(src.modelVariant);
  if (modelVariant !== undefined) {
    out.modelVariant = modelVariant;
    hasAny = true;
  }
  const modelFormat = enumOf(src.modelFormat, MODEL_FORMATS);
  if (modelFormat !== undefined) {
    out.modelFormat = modelFormat;
    hasAny = true;
  }
  for (const key of ['enableMtp', 'mtpAdaptiveDepth', 'reuseCache'] as const) {
    if (typeof src[key] === 'boolean') {
      out[key] = src[key];
      hasAny = true;
    }
  }
  const reasoningEffort = enumOf(src.reasoningEffort, REASONING_EFFORTS);
  if (reasoningEffort !== undefined) {
    out.reasoningEffort = reasoningEffort;
    hasAny = true;
  }
  for (const key of ['temperature', 'topP'] as const) {
    const n = nonNeg(src[key]);
    if (n !== undefined) {
      out[key] = n;
      hasAny = true;
    }
  }
  return hasAny ? out : undefined;
}

function itlStatsOf(value: unknown): ItlStatsRecord | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined;
  const src = value as Record<string, unknown>;
  const samples = nonNegInt(src.samples);
  const mean = nonNeg(src.mean);
  const p50 = nonNeg(src.p50);
  const p95 = nonNeg(src.p95);
  const p99 = nonNeg(src.p99);
  const max = nonNeg(src.max);
  const stallsOver500Ms = nonNegInt(src.stallsOver500Ms);
  if (
    samples === undefined ||
    mean === undefined ||
    p50 === undefined ||
    p95 === undefined ||
    p99 === undefined ||
    max === undefined ||
    stallsOver500Ms === undefined
  ) {
    return undefined;
  }
  const out: ItlStatsRecord = { samples, mean, p50, p95, p99, max, stallsOver500Ms };
  if (Array.isArray(src.topStalls)) {
    const stalls: ItlStallRecord[] = [];
    for (const item of src.topStalls as unknown[]) {
      if (stalls.length >= ITL_TOP_STALLS_MAX) break;
      if (typeof item !== 'object' || item === null) continue;
      const s = item as Record<string, unknown>;
      const tokenIndex = nonNegInt(s.tokenIndex);
      const ms = nonNeg(s.ms);
      if (tokenIndex !== undefined && ms !== undefined) {
        const offsetMs = nonNeg(s.offsetMs);
        stalls.push(offsetMs !== undefined ? { tokenIndex, ms, offsetMs } : { tokenIndex, ms });
      }
    }
    if (stalls.length > 0) out.topStalls = stalls;
  }
  return out;
}

function ttftPartsOf(value: unknown): TurnTtftPartsRecord | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined;
  const src = value as Record<string, unknown>;
  const ownPrefill = nonNeg(src.ownPrefill);
  const claimWait = nonNeg(src.claimWait);
  const decode = nonNeg(src.decode);
  const otherPrefill = nonNeg(src.otherPrefill);
  if (ownPrefill === undefined || claimWait === undefined || decode === undefined || otherPrefill === undefined) {
    return undefined;
  }
  return { ownPrefill, claimWait, decode, otherPrefill };
}

function decodeGapCausesOf(value: unknown): TurnDecodeGapCausesRecord | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined;
  const src = value as Record<string, unknown>;
  const prefillUnit = nonNegInt(src.prefillUnit);
  const claimWait = nonNegInt(src.claimWait);
  const ssdRead = nonNegInt(src.ssdRead);
  const poolRelease = nonNegInt(src.poolRelease);
  const replan = nonNegInt(src.replan);
  const other = nonNegInt(src.other);
  const prefillMs = nonNeg(src.prefillMs);
  if (
    prefillUnit === undefined ||
    claimWait === undefined ||
    ssdRead === undefined ||
    poolRelease === undefined ||
    replan === undefined ||
    other === undefined ||
    prefillMs === undefined
  ) {
    return undefined;
  }
  return { prefillUnit, claimWait, ssdRead, poolRelease, replan, other, prefillMs };
}

function poolGrowOf(value: unknown): TurnPoolGrowRecord | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined;
  const src = value as Record<string, unknown>;
  const count = nonNegInt(src.count);
  const totalMs = nonNeg(src.totalMs);
  const drainMs = nonNeg(src.drainMs);
  const growMs = nonNeg(src.growMs);
  const allocMs = nonNeg(src.allocMs);
  const copyMs = nonNeg(src.copyMs);
  const syncMs = nonNeg(src.syncMs);
  const oomRetries = nonNegInt(src.oomRetries);
  if (
    count === undefined ||
    totalMs === undefined ||
    drainMs === undefined ||
    growMs === undefined ||
    allocMs === undefined ||
    copyMs === undefined ||
    syncMs === undefined ||
    oomRetries === undefined
  ) {
    return undefined;
  }
  return { count, totalMs, drainMs, growMs, allocMs, copyMs, syncMs, oomRetries };
}

function profilePhasesOf(value: unknown): ProfilePhaseRecord[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const out: ProfilePhaseRecord[] = [];
  for (const item of value as unknown[]) {
    if (out.length >= PROFILE_PHASES_MAX) break;
    if (typeof item !== 'object' || item === null) continue;
    const src = item as Record<string, unknown>;
    const name = safeIdentifier(src.name);
    const totalMs = nonNeg(src.totalMs);
    const count = nonNegInt(src.count);
    if (name === undefined || totalMs === undefined || count === undefined) continue;
    const avgUsPerToken = nonNeg(src.avgUsPerToken);
    out.push(avgUsPerToken !== undefined ? { name, totalMs, avgUsPerToken, count } : { name, totalMs, count });
  }
  return out.length > 0 ? out : undefined;
}

function turnMemOf(value: unknown): TurnMemRecord | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined;
  const src = value as Record<string, unknown>;
  const out: TurnMemRecord = {};
  let hasAny = false;
  for (const key of [
    'physFootprint',
    'peakPhysFootprint',
    'swapUsed',
    'diskReadBytesDelta',
    'memorystatusLevel',
  ] as const) {
    const n = nonNeg(src[key]);
    if (n !== undefined) {
      out[key] = n;
      hasAny = true;
    }
  }
  return hasAny ? out : undefined;
}

function turnGovDeltaOf(value: unknown): TurnGovDeltaRecord | undefined {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return undefined;
  const src = value as Record<string, unknown>;
  const replans = nonNegInt(src.replans);
  const resourceSuspensions = nonNegInt(src.resourceSuspensions);
  const resourceTimeouts = nonNegInt(src.resourceTimeouts);
  const deniedReservations = nonNegInt(src.deniedReservations);
  const metalOutOfMemory = nonNegInt(src.metalOutOfMemory);
  const publicationsRefused = nonNegInt(src.publicationsRefused);
  if (
    replans === undefined ||
    resourceSuspensions === undefined ||
    resourceTimeouts === undefined ||
    deniedReservations === undefined ||
    metalOutOfMemory === undefined ||
    publicationsRefused === undefined
  ) {
    return undefined;
  }
  return {
    replans,
    resourceSuspensions,
    resourceTimeouts,
    deniedReservations,
    metalOutOfMemory,
    publicationsRefused,
  };
}

const CLIENT_SESSION_MIN = 8;
const CLIENT_SESSION_MAX = 64;
const PROC_KEY_MIN = 3;
const PROC_KEY_MAX = 48;

/** `value` when it is `<digits>-<digits>` (3–48 chars, both halves nonempty ASCII digits); else `undefined`. */
export function procKeyOf(value: unknown): string | undefined {
  if (typeof value !== 'string' || value.length < PROC_KEY_MIN || value.length > PROC_KEY_MAX) {
    return undefined;
  }
  let dashIndex = -1;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (c === 45) {
      if (dashIndex !== -1) return undefined;
      dashIndex = i;
    } else if (c < 48 || c > 57) {
      return undefined;
    }
  }
  if (dashIndex <= 0 || dashIndex >= value.length - 1) return undefined;
  return value;
}

/** `value` when it has the id shape, else undefined: it lands on disk and may name a file, so never free text. */
export function clientSessionId(value: unknown): string | undefined {
  if (typeof value !== 'string' || value.length < CLIENT_SESSION_MIN || value.length > CLIENT_SESSION_MAX) {
    return undefined;
  }
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const digit = c >= 48 && c <= 57;
    const upper = c >= 65 && c <= 90;
    const lower = c >= 97 && c <= 122;
    if (!digit && !upper && !lower && c !== 45) return undefined;
  }
  return value;
}

/** The eight kinds when each is a whole count ≥ 0 and they sum to `promptTokens`; else undefined. */
export function promptPartsOf(value: unknown, promptTokens: number | undefined): PromptPartsRecord | undefined {
  if (promptTokens === undefined || typeof value !== 'object' || value === null) return undefined;
  const source = value as Record<string, unknown>;
  const out = {} as PromptPartsRecord;
  let sum = 0;
  for (const key of PROMPT_PART_KEYS) {
    const n = nonNegInt(source[key]);
    if (n === undefined) return undefined;
    out[key] = n;
    sum += n;
  }
  return sum === promptTokens ? out : undefined;
}

/** First {@link MTP_ACCEPT_BY_POS_MAX} finite entries, each clamped to [0, 1] and rounded to 4 decimals. */
export function rateList(value: unknown): number[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const out: number[] = [];
  for (const entry of value as unknown[]) {
    if (out.length >= MTP_ACCEPT_BY_POS_MAX) break;
    if (typeof entry !== 'number' || !Number.isFinite(entry)) continue;
    const clamped = entry < 0 ? 0 : entry > 1 ? 1 : entry;
    out.push(Math.round(clamped * 1e4) / 1e4);
  }
  return out;
}

function nonEmptyString(value: unknown): string | undefined {
  return typeof value === 'string' && value.length > 0 ? value : undefined;
}

export class MetricsTrace {
  readonly enabled: boolean;
  private readonly dir: string;
  private readonly now: () => number;
  /** The day file whose directory is known to exist. */
  private readyFile: string | null = null;

  constructor(opts?: { dir?: string; now?: () => number }) {
    this.enabled = !metricsEnvDisabled();
    this.dir = opts?.dir ?? metricsTraceDir();
    this.now = opts?.now ?? Date.now;
  }

  /** `<dir>/<YYYY-MM-DD>-<pid>.jsonl` — UTC date so rotation is timezone-stable. */
  currentFile(): string {
    const date = new Date(this.now()).toISOString().slice(0, 10);
    return join(this.dir, `${date}-${process.pid}.jsonl`);
  }

  /**
   * Append one allowlisted JSON line. Never throws: a broken sink must not
   * surface into the inference path. Excess input properties are dropped — the
   * record is rebuilt field by field so free text can never reach disk. A
   * record whose `outcome`, `endpoint` or `dispatch` is not a known value is
   * dropped.
   */
  record(rec: MetricsTraceInput): void {
    if (!this.enabled) return;
    try {
      const outcome = enumOf(rec.outcome, TURN_OUTCOMES);
      const endpoint = enumOf(rec.endpoint, TURN_ENDPOINTS);
      const dispatch = enumOf(rec.dispatch, TURN_DISPATCHES);
      if (outcome === undefined || endpoint === undefined || dispatch === undefined) return;
      if (typeof rec.traceId !== 'string' || typeof rec.model !== 'string') return;
      const out: MetricsTraceRecord = {
        v: 2,
        traceId: rec.traceId,
        ts: finite(rec.ts) ?? this.now(),
        pid: process.pid,
        model: rec.model,
        outcome,
        endpoint,
        stream: rec.stream === true,
        dispatch,
        finishReason: safeReason(rec.finishReason),
        durationMs: nonNeg(rec.durationMs) ?? 0,
        toolCount: nonNegInt(rec.toolCount) ?? 0,
        imageCount: nonNegInt(rec.imageCount) ?? 0,
        concurrency: nonNegInt(rec.concurrency) ?? 0,
        concurrencyPeak: nonNegInt(rec.concurrencyPeak) ?? 0,
      };
      const procKey = procKeyOf(rec.procKey);
      if (procKey !== undefined) out.procKey = procKey;
      const startTs = nonNegInt(rec.startTs);
      if (startTs !== undefined) out.startTs = startTs;
      const firstTokenTs = nonNegInt(rec.firstTokenTs);
      if (firstTokenTs !== undefined) out.firstTokenTs = firstTokenTs;
      const sessionId = nonEmptyString(rec.sessionId);
      if (sessionId !== undefined) out.sessionId = sessionId;
      const clientSession = clientSessionId(rec.clientSession);
      const clientCall = enumOf(rec.clientCall, CLIENT_CALLS);
      if (clientSession !== undefined && clientCall !== undefined) {
        out.clientSession = clientSession;
        out.clientCall = clientCall;
        const clientTurn = nonNegInt(rec.clientTurn);
        if (clientCall === 'turn' && clientTurn !== undefined) out.clientTurn = clientTurn;
      }
      const modelId = nonEmptyString(rec.modelId);
      if (modelId !== undefined) out.modelId = modelId;
      const modelType = nonEmptyString(rec.modelType);
      if (modelType !== undefined) out.modelType = modelType;
      if (outcome === 'error') {
        const errorKind = enumOf(rec.errorKind, TURN_ERROR_KINDS);
        if (errorKind !== undefined) out.errorKind = errorKind;
        const errorCode = safeErrorCode(rec.errorCode);
        if (errorCode !== undefined) out.errorCode = errorCode;
      }
      if (outcome !== 'ok') {
        const failPhase = enumOf(rec.failPhase, TURN_FAIL_PHASES);
        if (failPhase !== undefined) out.failPhase = failPhase;
      }
      for (const key of [
        'queueMs',
        'loadWaitMs',
        'resolveMs',
        'preDispatchMs',
        'preflightMs',
        'serverPrepMs',
        'ttftMs',
        'nativeFirstTokenMs',
        'startToFirstTokenMs',
        'waitMs',
        'slotMs',
        'prepareMs',
        'setupMs',
        'decodeElapsedMs',
      ] as const) {
        const value = nonNeg(rec[key]);
        if (value !== undefined) out[key] = value;
      }
      const slotReason = enumOf(rec.slotReason, TURN_SLOT_REASONS);
      if (slotReason !== undefined) out.slotReason = slotReason;
      for (const key of [
        'promptTokens',
        'cachedTokens',
        'outputTokens',
        'reasoningTokens',
        'reasoningCutAt',
        'reasoningStrayCloses',
        'thinkingBudget',
        'outputCap',
        'prefillDoneTokens',
        'ctxWindow',
        'mtpCycles',
        'mtpProposed',
        'mtpAcceptedDrafts',
        'toolCallCount',
      ] as const) {
        const value = nonNegInt(rec[key]);
        if (value !== undefined) out[key] = value;
      }
      if (outcome === 'ok') {
        const promptParts = promptPartsOf(rec.promptParts, out.promptTokens);
        if (promptParts !== undefined) out.promptParts = promptParts;
      }
      const reasoningClose = enumOf(rec.reasoningClose, TURN_REASONING_CLOSES);
      if (reasoningClose !== undefined) out.reasoningClose = reasoningClose;
      const cyclePeriod = nonNegInt(rec.reasoningCyclePeriod);
      if (cyclePeriod !== undefined && cyclePeriod > 0) out.reasoningCyclePeriod = cyclePeriod;
      const budgetFrom = enumOf(rec.thinkingBudgetFrom, TURN_BUDGET_FROM);
      if (budgetFrom !== undefined) out.thinkingBudgetFrom = budgetFrom;
      if (rec.thinkingGuard === true) out.thinkingGuard = true;
      const prefillMs = positive(rec.prefillMs);
      const prefillTokens = nonNegInt(rec.prefillTokens);
      if (outcome === 'ok' && prefillMs !== undefined && prefillTokens !== undefined && prefillTokens > 0) {
        out.prefillMs = prefillMs;
        out.prefillTokens = prefillTokens;
      }
      const prefillOwnMs = nonNeg(rec.prefillOwnMs);
      if (prefillOwnMs !== undefined) out.prefillOwnMs = prefillOwnMs;
      const decodeTps = positive(rec.decodeTps);
      if (decodeTps !== undefined) out.decodeTps = decodeTps;
      for (const key of [
        'mtpMeanAccepted',
        'mtpMeanDrafts',
        'mtpMeanDepth',
        'mtpVerifyRows',
        'memActiveBytes',
        'memPeakBytes',
        'memCacheBytes',
      ] as const) {
        const value = nonNeg(rec[key]);
        if (value !== undefined) out[key] = value;
      }
      const turnConfig = turnConfigOf(rec.turnConfig);
      if (turnConfig !== undefined) out.turnConfig = turnConfig;
      const pipelinesCreated = nonNegInt(rec.pipelinesCreated);
      const pipelineCreateMs = nonNeg(rec.pipelineCreateMs);
      if (pipelinesCreated !== undefined && pipelineCreateMs !== undefined) {
        out.pipelinesCreated = pipelinesCreated;
        out.pipelineCreateMs = pipelineCreateMs;
      }
      const mtpAcceptByPos = rateList(rec.mtpAcceptByPos);
      if (mtpAcceptByPos !== undefined) out.mtpAcceptByPos = mtpAcceptByPos;
      // Every cold-tier delta comes off ONE list, so a counter can only be
      // dropped from the JSONL by being dropped from `COLD_DELTA_FIELDS` —
      // which `__test__/server/cold-counter-fields.test.ts` pins to the native structs.
      for (const key of COLD_DELTA_FIELDS) {
        const value = finite(rec[key]);
        if (value !== undefined) out[key] = value;
      }
      // A cache identity is only meaningful for a tier that was actually open;
      // an empty root would create a bucket no dashboard root can ever match.
      if (typeof rec.coldRoot === 'string' && rec.coldRoot.length > 0) out.coldRoot = rec.coldRoot;
      if (typeof rec.coldEnabled === 'boolean') out.coldEnabled = rec.coldEnabled;
      const stateTier = enumOf(rec.stateTier, STATE_TIER_MODES);
      if (stateTier !== undefined) out.stateTier = stateTier;
      for (const key of [
        'statePublicationsRefused',
        'stateDiskPublications',
        'statePublicationsRefusedTotal',
      ] as const) {
        const value = nonNegInt(rec[key]);
        if (value !== undefined) out[key] = value;
      }
      const coldCorruptionsTotal = finite(rec.coldCorruptionsTotal);
      if (coldCorruptionsTotal !== undefined) out.coldCorruptionsTotal = coldCorruptionsTotal;
      const coldQueueDropsTotal = finite(rec.coldQueueDropsTotal);
      if (coldQueueDropsTotal !== undefined) out.coldQueueDropsTotal = coldQueueDropsTotal;
      const coldWriteErrorsTotal = finite(rec.coldWriteErrorsTotal);
      if (coldWriteErrorsTotal !== undefined) out.coldWriteErrorsTotal = coldWriteErrorsTotal;
      for (const key of RESIDENCY_DELTA_FIELDS) {
        const value = nonNeg(rec[key]);
        if (value !== undefined) out[key] = value;
      }
      const expertResidency = enumOf(rec.expertResidency, EXPERT_RESIDENCIES);
      if (expertResidency !== undefined) out.expertResidency = expertResidency;
      const expertSlots = nonNegInt(rec.expertSlots);
      if (expertSlots !== undefined) out.expertSlots = expertSlots;

      const prefixMatchSource = enumOf(rec.prefixMatchSource, PREFIX_MATCH_SOURCES);
      if (prefixMatchSource !== undefined) out.prefixMatchSource = prefixMatchSource;
      const prefixPromptDiverged = enumOf(rec.prefixPromptDiverged, PREFIX_PROMPT_DIVERGED);
      if (prefixPromptDiverged !== undefined) {
        out.prefixPromptDiverged = prefixPromptDiverged;
        if (prefixPromptDiverged === 'message') {
          const prefixDivergeMsgIndex = nonNegInt(rec.prefixDivergeMsgIndex);
          if (prefixDivergeMsgIndex !== undefined) out.prefixDivergeMsgIndex = prefixDivergeMsgIndex;
        }
      }
      for (const key of ['prevPromptTokens', 'prevCachedTokens', 'prefixReuseLostTokens'] as const) {
        const value = nonNegInt(rec[key]);
        if (value !== undefined) out[key] = value;
      }
      const prevTurnGapMs = nonNeg(rec.prevTurnGapMs);
      if (prevTurnGapMs !== undefined) out.prevTurnGapMs = prevTurnGapMs;
      const itlMs = itlStatsOf(rec.itlMs);
      if (itlMs !== undefined) out.itlMs = itlMs;
      const ttftPartsMs = ttftPartsOf(rec.ttftPartsMs);
      if (ttftPartsMs !== undefined) out.ttftPartsMs = ttftPartsMs;
      const decodeGapCauses = decodeGapCausesOf(rec.decodeGapCauses);
      if (decodeGapCauses !== undefined) out.decodeGapCauses = decodeGapCauses;
      const poolGrow = poolGrowOf(rec.poolGrow);
      if (poolGrow !== undefined) out.poolGrow = poolGrow;
      const turnMem = turnMemOf(rec.turnMem);
      if (turnMem !== undefined) out.turnMem = turnMem;
      const turnGovDelta = turnGovDeltaOf(rec.turnGovDelta);
      if (turnGovDelta !== undefined) out.turnGovDelta = turnGovDelta;

      if (rec.perfMetrics === true) {
        out.perfMetrics = true;
        const profilePhases = profilePhasesOf(rec.profilePhases);
        if (profilePhases !== undefined) out.profilePhases = profilePhases;
      }

      this.append(`${JSON.stringify(out)}\n`);
    } catch {
      // Telemetry is best-effort; a broken sink must never break inference.
    }
  }

  private append(line: string): void {
    const file = this.currentFile();
    if (this.readyFile !== file) {
      mkdirSync(dirname(file), { recursive: true });
      this.readyFile = file;
    }
    try {
      appendFileSync(file, line);
    } catch {
      // The directory may have been removed under a cached flag: heal once.
      this.readyFile = null;
      mkdirSync(dirname(file), { recursive: true });
      appendFileSync(file, line);
      this.readyFile = file;
    }
  }
}
