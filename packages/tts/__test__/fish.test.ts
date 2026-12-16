import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { inspectTtsConfig } from '../src/catalog.js';
import { InvalidReferenceAudioError } from '../src/errors.js';
import { loadFishS2ProBackend } from '../src/fish.js';
import { loadTtsModel } from '../src/index.js';
import { createTtsModel } from '../src/model.js';
import type { BackendOptions } from '../src/model.js';

const mock = vi.hoisted(() => ({
  metadata: {
    family: 'fish_s2_pro',
    modelType: 'fish_qwen3_omni',
    sampleRate: 44100,
    channels: 1,
    samplesPerFrame: 2048,
    numCodebooks: 10,
    voiceCloning: true,
    audioStreaming: true,
  },
  loadArgs: [] as [string, string | null | undefined][],
  startArgs: [] as [string, Record<string, unknown>][],
  hasVoice: vi.fn(async (id: string) => id === 'prepared'),
  cancelPreparation: vi.fn(),
  prepareVoice: vi.fn(async () => 'prepared'),
  releaseVoice: vi.fn(async () => undefined),
  dispose: vi.fn(async () => undefined),
  waitFinished: vi.fn(async () => undefined),
}));

vi.mock('@mlx-node/core', () => ({
  FishS2ProTtsModel: {
    async load(path: string, optionsJson?: string | null) {
      mock.loadArgs.push([path, optionsJson]);
      return {
        metadata: JSON.stringify(mock.metadata),
        start(text: string, optionsJson: string) {
          mock.startArgs.push([text, JSON.parse(optionsJson)]);
          return {
            next: async () => ({
              samples: new Float32Array([0.25, -0.25]),
              finished: true,
              finishReason: 'eos',
              synthesisMs: 12,
              firstPcmMs: 5,
            }),
            cancel: () => {},
            waitFinished: mock.waitFinished,
          };
        },
        prepareVoice: mock.prepareVoice,
        hasVoice: mock.hasVoice,
        cancelVoicePreparation: mock.cancelPreparation,
        releaseVoice: mock.releaseVoice,
        dispose: mock.dispose,
      };
    },
  },
}));

const options = (overrides: Partial<BackendOptions> = {}): BackendOptions => ({
  voice: 'default',
  language: 'auto',
  chunkDurationMs: 160,
  audioBufferSeconds: 1,
  suppressBootstrapSilence: false,
  ...overrides,
});

afterEach(() => {
  mock.hasVoice.mockClear();
  mock.cancelPreparation.mockClear();
  mock.prepareVoice.mockClear();
  mock.releaseVoice.mockClear();
  mock.dispose.mockClear();
  mock.waitFinished.mockClear();
});

describe('Fish S2-Pro backend adapter', () => {
  it('matches inspectTtsConfig capabilities exactly and loads with null options', async () => {
    const backend = await loadFishS2ProBackend('/fish-model');
    expect(mock.loadArgs.at(-1)).toEqual(['/fish-model', null]);

    const catalogCaps = inspectTtsConfig({
      model_type: 'fish_qwen3_omni',
      sample_rate: mock.metadata.sampleRate,
      text_config: {},
      audio_decoder_config: {},
    });
    expect(backend.capabilities).toEqual(catalogCaps);
    expect(JSON.stringify(backend.capabilities)).toBe(JSON.stringify(catalogCaps));
  });

  it('validates malformed instructionCache options before calling native load', async () => {
    const before = mock.loadArgs.length;
    await expect(loadFishS2ProBackend('/fish-model', { instructionCache: { maxBytes: -1 } })).rejects.toThrow(
      RangeError,
    );
    await expect(
      loadFishS2ProBackend('/fish-model', { instructionCache: { enabled: 'yes' as unknown as boolean } }),
    ).rejects.toThrow(TypeError);
    expect(mock.loadArgs.length).toBe(before);

    await loadFishS2ProBackend('/fish-model', { instructionCache: { enabled: true, maxEntries: 4 } });
    expect(mock.loadArgs.at(-1)).toEqual(['/fish-model', null]);
  });

  it('maps SDK options and derives frame/chunk/maxFrames values from 2048/44100 frames', async () => {
    const backend = await loadFishS2ProBackend('/fish-model');
    const stream = backend.start(
      'Hello [laugh] world.',
      options({
        instruct: 'Speak calmly.',
        preparedVoiceId: 'voice-1',
        temperature: 0.7,
        topK: 30,
        topP: 0.8,
        seed: 42,
      }),
    );
    expect(mock.startArgs.at(-1)).toEqual([
      'Hello [laugh] world.',
      {
        instruct: 'Speak calmly.',
        prepared_voice_id: 'voice-1',
        temperature: 0.7,
        top_k: 30,
        top_p: 0.8,
        seed: 42,
        // frameMs = 2048 * 1000 / 44100 ≈ 46.4399 ms
        // chunkFrames = ceil(160 / 46.4399) = 4
        // bufferChunks = floor(1000 / (4 * 46.4399)) = 5
        chunk_frames: 4,
        buffer_chunks: 5,
        max_frames: 1024,
      },
    ]);
    await stream.waitFinished();
    expect(mock.waitFinished).toHaveBeenCalledTimes(1);

    backend.start('Short.', options({ chunkDurationMs: 1, audioBufferSeconds: 1, maxDurationSeconds: 1 }));
    // chunkFrames = max(1, ceil(1 / 46.4399)) = 1
    // bufferChunks = floor(1000 / 46.4399) = 21
    // maxFrames = ceil(1000 / 46.4399) = 22
    expect(mock.startArgs.at(-1)?.[1]).toMatchObject({
      chunk_frames: 1,
      buffer_chunks: 21,
      max_frames: 22,
    });
  });

  it('rejects buffers above the native 4096-chunk capacity before generation', async () => {
    const backend = await loadFishS2ProBackend('/fish-model');
    const before = mock.startArgs.length;
    expect(() => backend.start('x', options({ audioBufferSeconds: 1000, chunkDurationMs: 160 }))).toThrow(RangeError);
    expect(() => backend.start('x', options({ audioBufferSeconds: 1000, chunkDurationMs: 160 }))).toThrow(
      'audioBufferSeconds/chunkDurationMs exceeds the native buffer capacity (4096 chunks)',
    );
    expect(mock.startArgs.length).toBe(before);
  });

  it('rejects non-default repetitionPenalty while accepting 1 or undefined', async () => {
    const backend = await loadFishS2ProBackend('/fish-model');
    const model = createTtsModel(backend);
    const before = mock.startArgs.length;

    expect(() => backend.start('x', options({ repetitionPenalty: 1.2 }))).toThrow(RangeError);
    await expect(model.synthesize('Hello.', { voice: 'default', repetitionPenalty: 0.8 })).rejects.toThrow(RangeError);
    expect(mock.startArgs.length).toBe(before);

    await expect(model.synthesize('Hello.', { voice: 'default', repetitionPenalty: 1 })).resolves.toMatchObject({
      sampleRate: 44100,
    });
    expect(mock.startArgs.length).toBe(before + 1);
    await model.dispose();
  });

  it('preserves InvalidArg reference validation as InvalidReferenceAudioError without relabeling other errors', async () => {
    const backend = await loadFishS2ProBackend('/fish-model');
    const invalid = Object.assign(new Error('Reference audio too long'), { code: 'InvalidArg' });
    mock.prepareVoice.mockRejectedValueOnce(invalid);
    await expect(backend.prepareVoice(new Float32Array([0]), 44100, 'Hi')).rejects.toMatchObject({
      name: 'InvalidReferenceAudioError',
      message: 'Reference audio too long',
      cause: invalid,
    });
    mock.prepareVoice.mockRejectedValueOnce(invalid);
    await expect(backend.prepareVoice(new Float32Array([0]), 44100, 'Hi')).rejects.toBeInstanceOf(
      InvalidReferenceAudioError,
    );
    const failure = new Error('Worker failed');
    mock.prepareVoice.mockRejectedValueOnce(failure);
    await expect(backend.prepareVoice(new Float32Array([0]), 44100, 'Hi')).rejects.toBe(failure);

    backend.cancelVoicePreparation!();
    expect(mock.cancelPreparation).toHaveBeenCalledTimes(1);
  });

  it('supports preset default voice, instructions, and reference voice cloning via createTtsModel', async () => {
    const backend = await loadFishS2ProBackend('/fish-model');
    const model = createTtsModel(backend);

    const presetAudio = await model.synthesize('Hello there.', {
      voice: 'default',
      instruct: 'Warm tone',
      seed: 7,
    });
    expect(presetAudio.sampleRate).toBe(44100);
    expect(presetAudio.channels).toBe(1);
    expect(Array.from(presetAudio.samples)).toEqual([0.25, -0.25]);
    // NON_STREAMING_CHUNK_DURATION_MS = 640 => ceil(640 / 46.4399) = 14, bufferChunks = 1
    expect(mock.startArgs.at(-1)?.[1]).toMatchObject({
      instruct: 'Warm tone',
      seed: 7,
      chunk_frames: 14,
      buffer_chunks: 1,
      max_frames: 1024,
    });

    expect(() => model.synthesizeStream('Hello', { voice: 'nonexistent' })).toThrow(
      'Unknown preset voice: nonexistent',
    );

    const prepared = await model.prepareVoice({
      audio: { samples: new Float32Array([0.1, -0.1]), sampleRate: 44100 },
      transcript: 'Reference transcript.',
    });
    expect(await prepared.status()).toBe('active');
    expect(mock.hasVoice).toHaveBeenCalledWith('prepared');

    for await (const _ of model.synthesizeStream('Cloned speech.', {
      voice: prepared,
      instruct: 'Whisper softly',
    }));
    expect(mock.startArgs.at(-1)?.[1]).toMatchObject({
      prepared_voice_id: 'prepared',
      instruct: 'Whisper softly',
      chunk_frames: 4,
      buffer_chunks: 5,
    });

    await prepared.dispose();
    expect(mock.releaseVoice).toHaveBeenCalledWith('prepared');

    await model.dispose();
    expect(mock.dispose).toHaveBeenCalledTimes(1);
  });

  it('dispatches fish_qwen3_omni in loadTtsModel', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'mlx-fish-tts-'));
    try {
      await writeFile(join(dir, 'config.json'), JSON.stringify({ model_type: 'fish_qwen3_omni' }));
      const model = await loadTtsModel(dir);
      expect(model.capabilities.family).toBe('fish_qwen3_omni');
      expect(model.capabilities.variant).toBe('s2_pro');
      expect(mock.loadArgs.at(-1)).toEqual([dir, null]);
      await model.dispose();
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
