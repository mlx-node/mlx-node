import type { FishAtdChunkResult, FishAtdModel, FishAtdSession, FishAtdSessionOptions } from '@mlx-node/core';
import { beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  loadFishAtdModel,
  parseFishAtdMetadata,
  type FishAtdMetadata,
  type FishAtdModelInstance,
  type FishAtdSessionInstance,
} from '../src/fish-atd.js';

const mockLoad = vi.hoisted(() => vi.fn<(path: string) => Promise<FishAtdModel>>());

vi.mock('@mlx-node/core', () => ({
  FishAtdModel: {
    load: mockLoad,
  },
}));

const TURN_NAMES = [
  '<|background_user_silent|>',
  '<|background_user_speak|>',
  '<|background_third_party|>',
  '<|user_turn_taken|>',
  '<|user_backchannel|>',
  '<|user_turn_end_eager|>',
  '<|user_turn_resumed|>',
  '<|user_turn_end|>',
] as const;

function makeRawMetadata(overrides: Record<string, unknown> = {}): string {
  return JSON.stringify({
    model_type: 'fish_atd',
    sample_rate: 16000,
    chunk_duration_sec: 0.32,
    chunk_samples: 5120,
    chunk_overhang_samples: 160,
    tokens_per_chunk: 8,
    audio_slots_per_chunk: 4,
    enc_frames: 300,
    enc_frame_slice: [35, 39],
    preroll_chunks: 4,
    soft_reset_chunks: 906,
    hard_reset_chunks: 2000,
    reset_quiet_chunks: 6,
    turn_names: [...TURN_NAMES],
    hidden_size: 2560,
    num_layers: 24,
    ...overrides,
  });
}

function makeChunkResult(overrides: Partial<FishAtdChunkResult> = {}): FishAtdChunkResult {
  return {
    chunk: 0,
    engineChunk: 4,
    ctxChunk: 4,
    tEndS: 0.32,
    state: '<|background_user_silent|>',
    rawToken: '<|background_user_silent|>',
    aggregatedToken: '<|background_user_silent|>',
    decodedToken: '<|background_user_silent|>',
    logits: [4.2, -1.1, -2.0, -3.5, -4.0, -4.5, -5.0, -5.5],
    probs: [0.99214, 0.00495, 0.00201, 0.00045, 0.00027, 0.00016, 0.0001, 0.00006],
    turnNames: [...TURN_NAMES],
    stepMs: 8.4,
    ...overrides,
  };
}

class FakeNativeSession {
  #samplesNeeded = 5280;
  readonly stepCalls: Array<{ pcm: Float32Array; playing: boolean | undefined; argCount: number }> = [];
  readonly resetContextCalls: string[] = [];
  resetCalls = 0;
  disposeCalls = 0;
  nextResult: FishAtdChunkResult = makeChunkResult();

  get samplesNeeded(): number {
    return this.#samplesNeeded;
  }

  async step(pcm: Float32Array, playing?: boolean): Promise<FishAtdChunkResult> {
    this.stepCalls.push({ pcm, playing, argCount: arguments.length });
    this.#samplesNeeded = 5120;
    return this.nextResult;
  }

  async reset(): Promise<undefined> {
    this.resetCalls += 1;
    this.#samplesNeeded = 5280;
    return undefined;
  }

  async resetContext(prefix: string): Promise<undefined> {
    this.resetContextCalls.push(prefix);
    this.#samplesNeeded = 5120;
    return undefined;
  }

  async dispose(): Promise<undefined> {
    this.disposeCalls += 1;
    this.#samplesNeeded = 0;
    return undefined;
  }
}

class FakeNativeModel {
  readonly metadata: string;
  readonly createSessionCalls: Array<{ options: FishAtdSessionOptions | undefined; argCount: number }> = [];
  readonly sessions: FakeNativeSession[] = [];
  healthy = true;
  panicReason: string | null = null;
  disposeCalls = 0;

  constructor(metadata = makeRawMetadata()) {
    this.metadata = metadata;
  }

  async createSession(options?: FishAtdSessionOptions): Promise<FishAtdSession> {
    this.createSessionCalls.push({ options, argCount: arguments.length });
    const session = new FakeNativeSession();
    this.sessions.push(session);
    return session as unknown as FishAtdSession;
  }

  isModelThreadHealthy(): boolean {
    return this.healthy;
  }

  modelThreadPanicReason(): string | null {
    return this.panicReason;
  }

  async dispose(): Promise<undefined> {
    this.disposeCalls += 1;
    return undefined;
  }
}

describe('parseFishAtdMetadata', () => {
  it('parses real fish_atd metadata JSON into camelCase FishAtdMetadata', () => {
    const parsed: FishAtdMetadata = parseFishAtdMetadata(makeRawMetadata());

    expect(parsed).toEqual({
      modelType: 'fish_atd',
      sampleRate: 16000,
      chunkDurationSec: 0.32,
      chunkSamples: 5120,
      chunkOverhangSamples: 160,
      tokensPerChunk: 8,
      audioSlotsPerChunk: 4,
      encFrames: 300,
      encFrameSlice: [35, 39],
      prerollChunks: 4,
      softResetChunks: 906,
      hardResetChunks: 2000,
      resetQuietChunks: 6,
      turnNames: [...TURN_NAMES],
      hiddenSize: 2560,
      numLayers: 24,
    });
  });

  it('accepts zero for non-negative chunk counters and overhang', () => {
    const parsed = parseFishAtdMetadata(
      makeRawMetadata({
        chunk_overhang_samples: 0,
        preroll_chunks: 0,
        soft_reset_chunks: 0,
        reset_quiet_chunks: 0,
        enc_frame_slice: [0, 4],
      }),
    );

    expect(parsed.chunkOverhangSamples).toBe(0);
    expect(parsed.prerollChunks).toBe(0);
    expect(parsed.softResetChunks).toBe(0);
    expect(parsed.resetQuietChunks).toBe(0);
    expect(parsed.encFrameSlice).toEqual([0, 4]);
  });

  it('rejects malformed JSON and non-object roots', () => {
    expect(() => parseFishAtdMetadata('{not valid json')).toThrow('Invalid Fish ATD metadata JSON');
    expect(() => parseFishAtdMetadata('null')).toThrow('expected a JSON object');
    expect(() => parseFishAtdMetadata('[]')).toThrow('expected a JSON object');
    expect(() => parseFishAtdMetadata('"fish_atd"')).toThrow('expected a JSON object');
    expect(() => parseFishAtdMetadata(123 as unknown as string)).toThrow('expected a JSON string');
  });

  it('rejects wrong or missing model_type', () => {
    expect(() => parseFishAtdMetadata(makeRawMetadata({ model_type: 'qwen3_asr' }))).toThrow(
      'Unsupported Fish ATD model_type: qwen3_asr',
    );
    expect(() => parseFishAtdMetadata(makeRawMetadata({ model_type: undefined }))).toThrow(
      'Unsupported Fish ATD model_type: undefined',
    );
  });

  it('rejects invalid numeric and integer fields', () => {
    expect(() => parseFishAtdMetadata(makeRawMetadata({ sample_rate: 0 }))).toThrow("'sample_rate'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ sample_rate: 16000.5 }))).toThrow("'sample_rate'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ sample_rate: '16000' }))).toThrow("'sample_rate'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ chunk_duration_sec: 0 }))).toThrow("'chunk_duration_sec'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ chunk_duration_sec: -0.32 }))).toThrow("'chunk_duration_sec'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ chunk_duration_sec: '0.32' }))).toThrow("'chunk_duration_sec'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ chunk_samples: 0 }))).toThrow("'chunk_samples'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ chunk_overhang_samples: -1 }))).toThrow(
      "'chunk_overhang_samples'",
    );
    expect(() => parseFishAtdMetadata(makeRawMetadata({ tokens_per_chunk: 0 }))).toThrow("'tokens_per_chunk'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ audio_slots_per_chunk: 0 }))).toThrow(
      "'audio_slots_per_chunk'",
    );
    expect(() => parseFishAtdMetadata(makeRawMetadata({ enc_frames: 0 }))).toThrow("'enc_frames'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ preroll_chunks: -1 }))).toThrow("'preroll_chunks'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ soft_reset_chunks: -1 }))).toThrow("'soft_reset_chunks'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ hard_reset_chunks: 0 }))).toThrow("'hard_reset_chunks'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ soft_reset_chunks: 2000, hard_reset_chunks: 2000 }))).toThrow(
      "must exceed 'soft_reset_chunks'",
    );
    expect(() => parseFishAtdMetadata(makeRawMetadata({ soft_reset_chunks: 2001, hard_reset_chunks: 2000 }))).toThrow(
      "must exceed 'soft_reset_chunks'",
    );
    expect(() => parseFishAtdMetadata(makeRawMetadata({ reset_quiet_chunks: -1 }))).toThrow("'reset_quiet_chunks'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ hidden_size: 0 }))).toThrow("'hidden_size'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ num_layers: 0 }))).toThrow("'num_layers'");
  });

  it('rejects invalid enc_frame_slice and turn_names', () => {
    expect(() => parseFishAtdMetadata(makeRawMetadata({ enc_frame_slice: [35] }))).toThrow("'enc_frame_slice'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ enc_frame_slice: [35, 39, 40] }))).toThrow("'enc_frame_slice'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ enc_frame_slice: [39, 35] }))).toThrow("'enc_frame_slice'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ enc_frame_slice: [35, 35] }))).toThrow("'enc_frame_slice'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ enc_frame_slice: [-1, 3] }))).toThrow("'enc_frame_slice'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ enc_frame_slice: [35.5, 39] }))).toThrow("'enc_frame_slice'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ turn_names: [] }))).toThrow("'turn_names'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ turn_names: 'not-an-array' }))).toThrow("'turn_names'");
    expect(() => parseFishAtdMetadata(makeRawMetadata({ turn_names: ['<|background_user_silent|>', ''] }))).toThrow(
      "'turn_names[1]'",
    );
    expect(() => parseFishAtdMetadata(makeRawMetadata({ turn_names: [123] }))).toThrow("'turn_names[0]'");
    expect(() =>
      parseFishAtdMetadata(
        makeRawMetadata({ turn_names: ['<|background_user_silent|>', '<|background_user_silent|>'] }),
      ),
    ).toThrow('duplicate turn token');
  });
});

describe('loadFishAtdModel', () => {
  beforeEach(() => {
    mockLoad.mockReset();
  });

  it('loads the model, parses metadata, and manages session lifecycle', async () => {
    const fakeNative = new FakeNativeModel();
    mockLoad.mockResolvedValue(fakeNative as unknown as FishAtdModel);

    const model: FishAtdModelInstance = await loadFishAtdModel('/tmp/fish-atd');

    expect(mockLoad).toHaveBeenCalledWith('/tmp/fish-atd');
    expect(model.native).toBe(fakeNative);
    expect(model.metadata.modelType).toBe('fish_atd');
    expect(model.metadata.sampleRate).toBe(16000);
    expect(model.metadata.chunkSamples).toBe(5120);
    expect(model.metadata.encFrameSlice).toEqual([35, 39]);
    expect(model.isModelThreadHealthy()).toBe(true);
    expect(model.modelThreadPanicReason()).toBeNull();

    fakeNative.healthy = false;
    fakeNative.panicReason = 'worker panic';
    expect(model.isModelThreadHealthy()).toBe(false);
    expect(model.modelThreadPanicReason()).toBe('worker panic');

    const options: FishAtdSessionOptions = {
      prerollChunks: 0,
      autoReset: false,
      initialState: '<|background_user_silent|>',
    };
    const session: FishAtdSessionInstance = await model.createSession(options);
    expect(fakeNative.createSessionCalls).toEqual([{ options, argCount: 1 }]);
    expect(session.samplesNeeded).toBe(5280);

    const pcm0 = new Float32Array(5280);
    const expectedResult = makeChunkResult({ decodedToken: '<|user_turn_taken|>', state: '<|background_user_speak|>' });
    const nativeSession = fakeNative.sessions[0];
    nativeSession.nextResult = expectedResult;

    const result0 = await session.step(pcm0, true);
    expect(result0).toBe(expectedResult);
    expect(nativeSession.stepCalls).toEqual([{ pcm: pcm0, playing: true, argCount: 2 }]);
    expect(session.samplesNeeded).toBe(5120);

    const pcm1 = new Float32Array(5120);
    await session.step(pcm1);
    expect(nativeSession.stepCalls[1]).toEqual({ pcm: pcm1, playing: undefined, argCount: 1 });

    expect(await session.reset()).toBeUndefined();
    expect(nativeSession.resetCalls).toBe(1);
    expect(session.samplesNeeded).toBe(5280);

    expect(await session.resetContext('<|background_user_silent|>')).toBeUndefined();
    expect(nativeSession.resetContextCalls).toEqual(['<|background_user_silent|>']);
    expect(session.samplesNeeded).toBe(5120);

    expect(await session.dispose()).toBeUndefined();
    expect(nativeSession.disposeCalls).toBe(1);
    expect(session.samplesNeeded).toBe(0);

    await model.createSession();
    expect(fakeNative.createSessionCalls[1]).toEqual({ options: undefined, argCount: 0 });

    expect(await model.dispose()).toBeUndefined();
    expect(fakeNative.disposeCalls).toBe(1);
  });

  it('disposes the native model if metadata parsing fails', async () => {
    const fakeNative = new FakeNativeModel('{broken');
    mockLoad.mockResolvedValue(fakeNative as unknown as FishAtdModel);

    await expect(loadFishAtdModel('/tmp/bad-fish-atd')).rejects.toThrow('Invalid Fish ATD metadata JSON');
    expect(fakeNative.disposeCalls).toBe(1);
  });
});
