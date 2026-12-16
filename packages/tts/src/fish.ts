import { InvalidReferenceAudioError } from './errors.js';
import type { TtsBackend } from './model.js';
import type { TtsCapabilities, TtsLoadOptions } from './types.js';

const DEFAULT_MAX_FRAMES = 1024;
const MAX_BUFFER_CHUNKS = 4096;

interface FishS2ProNativeMetadata {
  family: string;
  modelType: string;
  sampleRate: number;
  channels: number;
  samplesPerFrame: number;
  numCodebooks: number;
  voiceCloning: boolean;
  audioStreaming: boolean;
}

/** Codec frame scheduling belongs to this adapter, outside generic text sessions. */
export async function loadFishS2ProBackend(path: string, options: TtsLoadOptions = {}): Promise<TtsBackend> {
  // Fish S2-Pro does not use Qwen3's instruction cache; validate shared load
  // options up front so callers receive consistent errors across TTS families.
  for (const [name, value] of Object.entries({
    maxBytes: options.instructionCache?.maxBytes,
    maxEntries: options.instructionCache?.maxEntries,
  }))
    if (value !== undefined && (!Number.isSafeInteger(value) || value < 0))
      throw new RangeError(`Invalid instruction cache ${name}`);
  if (options.instructionCache?.enabled !== undefined && typeof options.instructionCache.enabled !== 'boolean')
    throw new TypeError('Instruction cache enabled must be boolean');

  const { FishS2ProTtsModel } = await import('@mlx-node/core');
  const native = await FishS2ProTtsModel.load(path, null);
  const meta = JSON.parse(native.metadata) as FishS2ProNativeMetadata;
  if (
    !Number.isFinite(meta.sampleRate) ||
    meta.sampleRate <= 0 ||
    !Number.isFinite(meta.samplesPerFrame) ||
    meta.samplesPerFrame <= 0
  )
    throw new Error('Invalid Fish S2-Pro native metadata');

  const capabilities: TtsCapabilities = {
    family: 'fish_qwen3_omni',
    variant: 's2_pro',
    sampleRate: meta.sampleRate,
    channels: meta.channels,
    voices: ['default'],
    languages: [],
    conditioning: [
      { voice: 'preset', instruct: 'supported' },
      { voice: 'reference', instruct: 'supported' },
    ],
    voiceCloning: meta.voiceCloning,
    textStreaming: 'segmented',
    audioStreaming: meta.audioStreaming,
  };

  return {
    capabilities,
    start(text, options) {
      if (options.repetitionPenalty !== undefined && options.repetitionPenalty !== 1)
        throw new RangeError(
          'Fish S2-Pro does not support repetitionPenalty (uses built-in repetition-aware sampling); omit it or pass 1',
        );
      const frameMs = (meta.samplesPerFrame * 1000) / capabilities.sampleRate;
      const chunkFrames = Math.max(1, Math.ceil(options.chunkDurationMs / frameMs));
      const bufferChunks = Math.max(1, Math.floor((options.audioBufferSeconds * 1000) / (chunkFrames * frameMs)));
      if (bufferChunks > MAX_BUFFER_CHUNKS)
        throw new RangeError('audioBufferSeconds/chunkDurationMs exceeds the native buffer capacity (4096 chunks)');
      const maxFrames =
        options.maxDurationSeconds === undefined
          ? DEFAULT_MAX_FRAMES
          : Math.max(1, Math.ceil((options.maxDurationSeconds * 1000) / frameMs));
      const stream = native.start(
        text,
        JSON.stringify({
          instruct: options.instruct,
          prepared_voice_id: options.preparedVoiceId,
          temperature: options.temperature,
          top_k: options.topK,
          top_p: options.topP,
          seed: options.seed,
          chunk_frames: chunkFrames,
          buffer_chunks: bufferChunks,
          max_frames: maxFrames,
        }),
      );
      return {
        next: () => stream.next(),
        cancel: () => stream.cancel(),
        waitFinished: async () => {
          await stream.waitFinished();
        },
      };
    },
    async prepareVoice(audio, sampleRate, transcript) {
      try {
        return await native.prepareVoice(audio, sampleRate, transcript);
      } catch (error) {
        if (error instanceof Error && 'code' in error && error.code === 'InvalidArg')
          throw new InvalidReferenceAudioError(error.message, { cause: error });
        throw error;
      }
    },
    hasVoice: (id) => native.hasVoice(id),
    cancelVoicePreparation: () => native.cancelVoicePreparation(),
    releaseVoice: async (id) => {
      await native.releaseVoice(id);
    },
    dispose: async () => {
      await native.dispose();
    },
  };
}
