import type { CohereAsrV2TranscribeOptions } from '@mlx-node/core';

import type { AsrCapabilities, AsrModel, AsrTask, AsrTranscribeOptions, AsrTranscriptMode } from './types.js';

function toCohereOptions(options?: AsrTranscribeOptions): CohereAsrV2TranscribeOptions | undefined {
  if (!options) return undefined;
  const out: CohereAsrV2TranscribeOptions = {};
  if (options.sampleRate !== undefined) out.sampleRate = options.sampleRate;
  if (options.language !== undefined) out.language = options.language;
  if (options.mode !== undefined) out.mode = options.mode;
  if (options.punctuation !== undefined) out.punctuation = options.punctuation;
  if (options.timestamps !== undefined) out.timestamps = options.timestamps;
  if (options.maxTokens !== undefined) out.maxTokens = options.maxTokens;
  if (options.dither !== undefined) out.dither = options.dither;
  return out;
}

export async function loadCohereAsrV2Model(modelPath: string): Promise<AsrModel> {
  const { CohereAsrV2Model } = await import('@mlx-node/core');
  const native = await CohereAsrV2Model.load(modelPath);
  const meta = native.metadata;
  const capabilities: AsrCapabilities = {
    family: 'cohere_asr_v2',
    variant: meta.variant,
    sampleRate: meta.sampleRate,
    streaming: 'none',
    wordTimestamps: meta.wordTimestamps,
    languages: [...meta.languages],
    modes: meta.modes.filter((mode: string): mode is AsrTranscriptMode => mode === 'verbatim' || mode === 'clean'),
    inputFormats: ['wav'],
  };
  return {
    capabilities,
    isModelThreadHealthy: () => native.isModelThreadHealthy(),
    modelThreadPanicReason: () => native.modelThreadPanicReason(),
    transcribe: (audio, options) => native.transcribe(audio, toCohereOptions(options)),
    startTranscription: (audio, options): AsrTask => native.startTranscription(audio, toCohereOptions(options)),
    async dispose() {
      await native.dispose();
    },
  };
}
