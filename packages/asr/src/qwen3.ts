import type { Qwen3AsrTranscribeOptions } from '@mlx-node/core';

import type { AsrCapabilities, AsrModel, AsrStreamOptions, AsrTask, AsrTranscribeOptions } from './types.js';

const QWEN3_ASR_CAPABILITIES: AsrCapabilities = {
  family: 'qwen3_asr',
  variant: 'default',
  sampleRate: 16000,
  streaming: 'revision',
  wordTimestamps: false,
  languages: [],
  modes: [],
  inputFormats: ['wav'],
};

function toQwen3Options(options?: AsrTranscribeOptions): Qwen3AsrTranscribeOptions | undefined {
  if (!options) return undefined;
  const out: Qwen3AsrTranscribeOptions = {};
  if (options.sampleRate !== undefined) out.sampleRate = options.sampleRate;
  if (options.language !== undefined) out.language = options.language;
  if (options.prompt !== undefined) out.prompt = options.prompt;
  if (options.maxTokens !== undefined) out.maxTokens = options.maxTokens;
  return out;
}

export async function loadQwen3AsrModel(modelPath: string): Promise<AsrModel> {
  const { Qwen3AsrModel } = await import('@mlx-node/core');
  const native = await Qwen3AsrModel.load(modelPath);
  return {
    capabilities: QWEN3_ASR_CAPABILITIES,
    isModelThreadHealthy: () => native.isModelThreadHealthy(),
    modelThreadPanicReason: () => native.modelThreadPanicReason(),
    transcribe: (audio, options) => native.transcribe(audio, toQwen3Options(options)),
    startTranscription: (audio, options): AsrTask => native.startTranscription(audio, toQwen3Options(options)),
    createStream: (options?: AsrStreamOptions) => native.createStream(options),
    async dispose() {
      await native.dispose();
    },
  };
}
