/** Native-free ASR metadata, also consumed by discovery and download tooling. */
import type { AsrCapabilities } from './types.js';

export const COHERE_ASR_V2_LANGUAGES = [
  'ar',
  'de',
  'el',
  'en',
  'es',
  'fr',
  'it',
  'ja',
  'ko',
  'nl',
  'pl',
  'pt',
  'vi',
  'zh',
] as const;

export const asrFamilies = {
  qwen3_asr: {
    variants: ['default'],
    streaming: 'revision',
    wordTimestamps: false,
    inputFormats: ['wav'],
  },
  cohere_asr_v2: {
    variants: ['2.0', 'nano'],
    streaming: 'none',
    wordTimestamps: true,
    languages: COHERE_ASR_V2_LANGUAGES,
    modes: ['verbatim', 'clean'],
    inputFormats: ['wav'],
  },
} as const;

function record(value: unknown, name: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(`Invalid ASR ${name}`);
  return value as Record<string, unknown>;
}

function positiveInteger(value: unknown, fallback: number, name: string): number {
  if (value === undefined) return fallback;
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) throw new Error(`Invalid ASR ${name}`);
  return value;
}

/** Inspect configuration without importing the addon or loading model weights. */
export function inspectAsrConfig(config: unknown, options?: { hasAlignmentTokenizer?: boolean }): AsrCapabilities {
  const model = record(config, 'configuration');
  if (model.model_type === 'qwen3_asr') {
    record(model.audio_config, 'audio configuration');
    record(model.text_config, 'text configuration');
    return {
      family: 'qwen3_asr',
      variant: 'default',
      sampleRate: 16000,
      streaming: 'revision',
      wordTimestamps: false,
      languages: [],
      modes: [],
      inputFormats: ['wav'],
    };
  }
  if (model.model_type === 'cohere_asr_v2') {
    const encoder = record(model.encoder_config, 'encoder configuration');
    record(model.decoder_config, 'decoder configuration');
    const numHiddenLayers = positiveInteger(encoder.num_hidden_layers, 48, 'encoder num_hidden_layers');
    const hiddenSize = positiveInteger(encoder.hidden_size, 1280, 'encoder hidden_size');
    const variant = numHiddenLayers <= 24 && hiddenSize <= 768 ? 'nano' : '2.0';
    const hasAlignmentHead =
      model.alignment_head_config !== null &&
      model.alignment_head_config !== undefined &&
      typeof model.alignment_head_config === 'object' &&
      !Array.isArray(model.alignment_head_config);
    const wordTimestamps = Boolean(hasAlignmentHead && options?.hasAlignmentTokenizer !== false);
    return {
      family: 'cohere_asr_v2',
      variant,
      sampleRate: 16000,
      streaming: 'none',
      wordTimestamps,
      languages: [...COHERE_ASR_V2_LANGUAGES],
      modes: ['verbatim', 'clean'],
      inputFormats: ['wav'],
    };
  }
  throw new Error(`Unsupported ASR model family: ${String(model.model_type)}`);
}
