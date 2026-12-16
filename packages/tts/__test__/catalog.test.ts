import { expect, it } from 'vite-plus/test';

import { inspectTtsConfig, ttsComponents, ttsFamilies } from '../src/catalog.js';

it.each([
  ['custom_voice', '0b6', 'preset', 'unsupported'],
  ['custom_voice', '1b7', 'preset', 'supported'],
  ['custom_voice', 'unknown', 'preset', 'unsupported'],
  ['base', '1b7', 'reference', 'unsupported'],
  ['voice_design', '1b7', 'description', 'supported'],
])('inspects the released %s/%s profile without weights', (variant, size, voice, instruct) => {
  expect(
    inspectTtsConfig(
      {
        model_type: 'qwen3_tts',
        tts_model_type: variant,
        tts_model_size: size,
        talker_config: { spk_id: { z: 2, a: 1 }, codec_language_id: { english: 3 } },
      },
      { output_sample_rate: 44100 },
    ),
  ).toMatchObject({
    variant,
    sampleRate: 44100,
    channels: 1,
    voices: ['a', 'z'],
    languages: ['english'],
    conditioning: [{ voice, instruct }],
    voiceCloning: variant === 'base',
  });
});

it.each([undefined, '0b6', 'unknown'])('rejects an unsupported VoiceDesign size: %s', (size) => {
  expect(() =>
    inspectTtsConfig(
      {
        model_type: 'qwen3_tts',
        tts_model_type: 'voice_design',
        tts_model_size: size,
        talker_config: {},
      },
      { output_sample_rate: 24000 },
    ),
  ).toThrow('Unknown VoiceDesign instruction profile');
});

it('still requires codec config for qwen3_tts', () => {
  expect(() =>
    inspectTtsConfig({
      model_type: 'qwen3_tts',
      tts_model_type: 'custom_voice',
      tts_model_size: '1b7',
      talker_config: {},
    }),
  ).toThrow('Invalid TTS codec configuration');
});

it('exposes fish_qwen3_omni metadata without speech_tokenizer components', () => {
  expect(ttsFamilies.fish_qwen3_omni).toEqual({
    variants: ['s2_pro'],
    components: [],
    textStreaming: 'segmented',
  });
  expect(ttsComponents({ model_type: 'fish_qwen3_omni' })).toEqual([]);
  expect(ttsComponents({ model_type: 'qwen3_tts' })).toEqual(['speech_tokenizer']);
});

it('inspects fish_qwen3_omni with default 44100 sample rate and no codec config', () => {
  expect(
    inspectTtsConfig({
      model_type: 'fish_qwen3_omni',
      text_config: {},
      audio_decoder_config: {},
    }),
  ).toEqual({
    family: 'fish_qwen3_omni',
    variant: 's2_pro',
    sampleRate: 44100,
    channels: 1,
    voices: ['default'],
    languages: [],
    conditioning: [
      { voice: 'preset', instruct: 'supported' },
      { voice: 'reference', instruct: 'supported' },
    ],
    voiceCloning: true,
    textStreaming: 'segmented',
    audioStreaming: true,
  });
});

it('inspects fish_qwen3_omni with a custom sample_rate', () => {
  expect(
    inspectTtsConfig({
      model_type: 'fish_qwen3_omni',
      sample_rate: 24000,
      text_config: {},
      audio_decoder_config: {},
    }),
  ).toMatchObject({
    family: 'fish_qwen3_omni',
    variant: 's2_pro',
    sampleRate: 24000,
  });
});

it.each([0, -1, 44100.5, '44100', null, 0x1_0000_0000])(
  'rejects invalid fish_qwen3_omni sample_rate: %s',
  (sample_rate) => {
    expect(() =>
      inspectTtsConfig({
        model_type: 'fish_qwen3_omni',
        sample_rate,
        text_config: {},
        audio_decoder_config: {},
      }),
    ).toThrow('Invalid TTS sample rate');
  },
);

it('rejects fish_qwen3_omni configs missing audio_decoder_config or text_config', () => {
  expect(() =>
    inspectTtsConfig({
      model_type: 'fish_qwen3_omni',
      text_config: {},
    }),
  ).toThrow('Invalid TTS audio decoder configuration');

  expect(() =>
    inspectTtsConfig({
      model_type: 'fish_qwen3_omni',
      audio_decoder_config: {},
    }),
  ).toThrow('Invalid TTS text configuration');
});
