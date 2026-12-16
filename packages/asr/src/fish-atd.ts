import type { FishAtdChunkResult, FishAtdModel, FishAtdSession, FishAtdSessionOptions } from '@mlx-node/core';

export type { FishAtdChunkResult, FishAtdSessionOptions };

/** Parsed metadata describing a loaded `fish_atd` streaming turn-detection model. */
export interface FishAtdMetadata {
  modelType: 'fish_atd';
  sampleRate: number;
  chunkDurationSec: number;
  chunkSamples: number;
  chunkOverhangSamples: number;
  tokensPerChunk: number;
  audioSlotsPerChunk: number;
  encFrames: number;
  encFrameSlice: [number, number];
  prerollChunks: number;
  softResetChunks: number;
  hardResetChunks: number;
  resetQuietChunks: number;
  turnNames: readonly string[];
  hiddenSize: number;
  numLayers: number;
}

/** Independent streaming turn-detection session backed by a loaded Fish ATD model. */
export interface FishAtdSessionInstance {
  /** Number of 16 kHz mono float32 PCM samples expected by the next `step()` call. */
  readonly samplesNeeded: number;
  /** Advance this session by one 320 ms chunk. */
  step(pcm: Float32Array, playing?: boolean): Promise<FishAtdChunkResult>;
  /** Reset this session back to chunk 0 (clears audio buffer, caches, and decode chain). */
  reset(): Promise<void>;
  /** Reset KV/GDN caches while preserving the continuous 16 kHz audio clock. */
  resetContext(prefix: string): Promise<void>;
  /** Release this session's KV/GDN caches and streaming mel buffer on the worker thread. */
  dispose(): Promise<void>;
}

/** Loaded Fish Audio Realtime1-Mini-ATD model with parsed metadata and typed session lifecycle. */
export interface FishAtdModelInstance {
  readonly native: FishAtdModel;
  readonly metadata: FishAtdMetadata;
  createSession(options?: FishAtdSessionOptions): Promise<FishAtdSessionInstance>;
  isModelThreadHealthy(): boolean;
  modelThreadPanicReason(): string | null;
  dispose(): Promise<void>;
}

function ownField(record: Record<string, unknown>, key: string): unknown {
  return Object.hasOwn(record, key) ? record[key] : undefined;
}

function requireRecord(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('Invalid Fish ATD metadata: expected a JSON object');
  }
  return value as Record<string, unknown>;
}

function requireInteger(record: Record<string, unknown>, field: string, min: number): number {
  const value = ownField(record, field);
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min) {
    const constraint = min === 0 ? 'non-negative integer' : `integer >= ${min}`;
    throw new Error(`Invalid Fish ATD metadata: '${field}' must be a ${constraint}`);
  }
  return value;
}

function requirePositiveFiniteNumber(record: Record<string, unknown>, field: string): number {
  const value = ownField(record, field);
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new Error(`Invalid Fish ATD metadata: '${field}' must be a positive finite number`);
  }
  return value;
}

function requireEncFrameSlice(record: Record<string, unknown>): [number, number] {
  const value = ownField(record, 'enc_frame_slice');
  if (!Array.isArray(value) || value.length !== 2) {
    throw new Error("Invalid Fish ATD metadata: 'enc_frame_slice' must be a 2-element integer tuple");
  }
  const [lo, hi] = value as [unknown, unknown];
  if (
    typeof lo !== 'number' ||
    !Number.isSafeInteger(lo) ||
    lo < 0 ||
    typeof hi !== 'number' ||
    !Number.isSafeInteger(hi) ||
    hi < 0 ||
    lo >= hi
  ) {
    throw new Error("Invalid Fish ATD metadata: 'enc_frame_slice' must be [lo, hi] with 0 <= lo < hi");
  }
  return [lo, hi];
}

function requireTurnNames(record: Record<string, unknown>): readonly string[] {
  const value = ownField(record, 'turn_names');
  if (!Array.isArray(value) || value.length === 0) {
    throw new Error("Invalid Fish ATD metadata: 'turn_names' must be a non-empty array of strings");
  }
  const names: string[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < value.length; i++) {
    const entry: unknown = value[i];
    if (typeof entry !== 'string' || entry.length === 0) {
      throw new Error(`Invalid Fish ATD metadata: 'turn_names[${i}]' must be a non-empty string`);
    }
    if (seen.has(entry)) {
      throw new Error(`Invalid Fish ATD metadata: duplicate turn token '${entry}' in 'turn_names'`);
    }
    seen.add(entry);
    names.push(entry);
  }
  return names;
}

/** Parse and validate the JSON metadata string exposed by `FishAtdModel.metadata`. */
export function parseFishAtdMetadata(raw: string): FishAtdMetadata {
  if (typeof raw !== 'string') {
    throw new Error('Invalid Fish ATD metadata: expected a JSON string');
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`Invalid Fish ATD metadata JSON: ${message}`, { cause: error });
  }

  const record = requireRecord(parsed);
  const modelType = ownField(record, 'model_type');
  if (modelType !== 'fish_atd') {
    throw new Error(`Unsupported Fish ATD model_type: ${String(modelType)}`);
  }

  const softResetChunks = requireInteger(record, 'soft_reset_chunks', 0);
  const hardResetChunks = requireInteger(record, 'hard_reset_chunks', 1);
  if (hardResetChunks <= softResetChunks) {
    throw new Error(
      `Invalid Fish ATD metadata: 'hard_reset_chunks' (${hardResetChunks}) must exceed 'soft_reset_chunks' (${softResetChunks})`,
    );
  }

  return {
    modelType: 'fish_atd',
    sampleRate: requireInteger(record, 'sample_rate', 1),
    chunkDurationSec: requirePositiveFiniteNumber(record, 'chunk_duration_sec'),
    chunkSamples: requireInteger(record, 'chunk_samples', 1),
    chunkOverhangSamples: requireInteger(record, 'chunk_overhang_samples', 0),
    tokensPerChunk: requireInteger(record, 'tokens_per_chunk', 1),
    audioSlotsPerChunk: requireInteger(record, 'audio_slots_per_chunk', 1),
    encFrames: requireInteger(record, 'enc_frames', 1),
    encFrameSlice: requireEncFrameSlice(record),
    prerollChunks: requireInteger(record, 'preroll_chunks', 0),
    softResetChunks,
    hardResetChunks,
    resetQuietChunks: requireInteger(record, 'reset_quiet_chunks', 0),
    turnNames: requireTurnNames(record),
    hiddenSize: requireInteger(record, 'hidden_size', 1),
    numLayers: requireInteger(record, 'num_layers', 1),
  };
}

function wrapFishAtdSession(native: FishAtdSession): FishAtdSessionInstance {
  return {
    get samplesNeeded(): number {
      return native.samplesNeeded;
    },
    step(pcm: Float32Array, playing?: boolean): Promise<FishAtdChunkResult> {
      return playing === undefined ? native.step(pcm) : native.step(pcm, playing);
    },
    async reset(): Promise<void> {
      await native.reset();
    },
    async resetContext(prefix: string): Promise<void> {
      await native.resetContext(prefix);
    },
    async dispose(): Promise<void> {
      await native.dispose();
    },
  };
}

/** Load a `fish_atd` checkpoint directory and return a typed model wrapper with parsed metadata. */
export async function loadFishAtdModel(modelPath: string): Promise<FishAtdModelInstance> {
  const core = await import('@mlx-node/core');
  const native = await core.FishAtdModel.load(modelPath);
  let metadata: FishAtdMetadata;
  try {
    metadata = parseFishAtdMetadata(native.metadata);
  } catch (error) {
    await native.dispose().catch(() => undefined);
    throw error;
  }

  return {
    native,
    metadata,
    async createSession(options?: FishAtdSessionOptions): Promise<FishAtdSessionInstance> {
      const session = options === undefined ? await native.createSession() : await native.createSession(options);
      return wrapFishAtdSession(session);
    },
    isModelThreadHealthy: () => native.isModelThreadHealthy(),
    modelThreadPanicReason: () => native.modelThreadPanicReason(),
    async dispose(): Promise<void> {
      await native.dispose();
    },
  };
}
