import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { COHERE_ASR_V2_LANGUAGES, asrFamilies, inspectAsrConfig } from '@mlx-node/asr/catalog';
import { describe, expect, it } from 'vite-plus/test';

describe('@mlx-node/asr/catalog', () => {
  it('stays strictly addon-free', () => {
    const dir = dirname(fileURLToPath(import.meta.url));
    const catalogSrc = readFileSync(resolve(dir, '../src/catalog.ts'), 'utf8');
    const typesSrc = readFileSync(resolve(dir, '../src/types.ts'), 'utf8');
    for (const src of [catalogSrc, typesSrc]) {
      expect(src).not.toContain('@mlx-node/core');
    }
  });

  it('exposes family metadata and all 14 Cohere-ASR v2 languages', () => {
    expect(asrFamilies.qwen3_asr.streaming).toBe('revision');
    expect(asrFamilies.qwen3_asr.wordTimestamps).toBe(false);
    expect(asrFamilies.cohere_asr_v2.streaming).toBe('none');
    expect(asrFamilies.cohere_asr_v2.wordTimestamps).toBe(true);
    expect(COHERE_ASR_V2_LANGUAGES).toEqual([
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
    ]);
  });

  it('inspects qwen3_asr configurations', () => {
    expect(
      inspectAsrConfig({
        model_type: 'qwen3_asr',
        audio_config: {},
        text_config: {},
      }),
    ).toEqual({
      family: 'qwen3_asr',
      variant: 'default',
      sampleRate: 16000,
      streaming: 'revision',
      wordTimestamps: false,
      languages: [],
      modes: [],
      inputFormats: ['wav'],
    });
  });

  it('rejects incomplete qwen3_asr configurations', () => {
    expect(() => inspectAsrConfig({ model_type: 'qwen3_asr', text_config: {} })).toThrow(/audio configuration/);
    expect(() => inspectAsrConfig({ model_type: 'qwen3_asr', audio_config: {} })).toThrow(/text configuration/);
  });

  it('inspects cohere_asr_v2 2.0 configurations with and without alignment tokenizer', () => {
    const baseConfig = {
      model_type: 'cohere_asr_v2',
      encoder_config: { num_hidden_layers: 48, hidden_size: 1280 },
      decoder_config: { num_hidden_layers: 8, hidden_size: 1024 },
      alignment_head_config: { word_timestamp_layer: 8, word_boundary_layer: 24 },
    };

    expect(inspectAsrConfig(baseConfig)).toEqual({
      family: 'cohere_asr_v2',
      variant: '2.0',
      sampleRate: 16000,
      streaming: 'none',
      wordTimestamps: true,
      languages: [...COHERE_ASR_V2_LANGUAGES],
      modes: ['verbatim', 'clean'],
      inputFormats: ['wav'],
    });

    expect(inspectAsrConfig(baseConfig, { hasAlignmentTokenizer: true }).wordTimestamps).toBe(true);
    expect(inspectAsrConfig(baseConfig, { hasAlignmentTokenizer: false }).wordTimestamps).toBe(false);

    const noAlignmentConfig = {
      model_type: 'cohere_asr_v2',
      encoder_config: { num_hidden_layers: 48, hidden_size: 1280 },
      decoder_config: {},
    };
    expect(inspectAsrConfig(noAlignmentConfig, { hasAlignmentTokenizer: true }).wordTimestamps).toBe(false);
  });

  it('detects cohere_asr_v2 nano vs 2.0 from encoder dimensions', () => {
    const nano = inspectAsrConfig({
      model_type: 'cohere_asr_v2',
      encoder_config: { num_hidden_layers: 24, hidden_size: 768 },
      decoder_config: {},
      alignment_head_config: {},
    });
    expect(nano.variant).toBe('nano');
    expect(nano.wordTimestamps).toBe(true);

    // Defaults to 48L / 1280 -> '2.0' when encoder dims are omitted
    const defaulted = inspectAsrConfig({
      model_type: 'cohere_asr_v2',
      encoder_config: {},
      decoder_config: {},
    });
    expect(defaulted.variant).toBe('2.0');
    expect(defaulted.wordTimestamps).toBe(false);

    // Only nano if BOTH num_hidden_layers <= 24 AND hidden_size <= 768
    expect(
      inspectAsrConfig({
        model_type: 'cohere_asr_v2',
        encoder_config: { num_hidden_layers: 24, hidden_size: 1024 },
        decoder_config: {},
      }).variant,
    ).toBe('2.0');
    expect(
      inspectAsrConfig({
        model_type: 'cohere_asr_v2',
        encoder_config: { num_hidden_layers: 32, hidden_size: 768 },
        decoder_config: {},
      }).variant,
    ).toBe('2.0');
  });

  it('rejects unsupported or invalid ASR configurations', () => {
    expect(() => inspectAsrConfig(null)).toThrow(/Invalid ASR configuration/);
    expect(() => inspectAsrConfig({ model_type: 'whisper' })).toThrow(/Unsupported ASR model family/);
    expect(() => inspectAsrConfig({ model_type: 'cohere_asr_v2', decoder_config: {} })).toThrow(
      /encoder configuration/,
    );
    expect(() => inspectAsrConfig({ model_type: 'cohere_asr_v2', encoder_config: {} })).toThrow(
      /decoder configuration/,
    );
    expect(() =>
      inspectAsrConfig({
        model_type: 'cohere_asr_v2',
        encoder_config: { num_hidden_layers: 0, hidden_size: 768 },
        decoder_config: {},
      }),
    ).toThrow(/num_hidden_layers/);
  });
});
