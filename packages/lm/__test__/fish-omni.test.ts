import type { ChatMessage, ChatResult, ToolCallResult } from '@mlx-node/core';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { ChatSession, countPromptTokens, type SessionCapableModel } from '../src/chat-session.js';
import {
  familyTraitsFor,
  launchPresetFor,
  matchFamily,
  QWEN35_SAMPLING_DEFAULTS,
  QWEN_SAMPLING_DEFAULTS,
  reasoningEffortsFor,
  UnsupportedModelTypeError,
} from '../src/family-data.js';
import { estimateFishOmniAudioClipTokens, FishOmniModel, prepareFishOmniTemplateMessages } from '../src/stream.js';

describe('fish_omni family registration', () => {
  describe('matchFamily (Thinker vs Drama 3 exclusion)', () => {
    it('matches Realtime1-Mini-Thinker configs with omitted or null audio_decoder_config', () => {
      expect(matchFamily('/models/thinker', { model_type: 'fish_omni' })).toBe('fish_omni');
      expect(
        matchFamily('/models/thinker', {
          model_type: 'fish_omni',
          architectures: ['FishOmniModel'],
          audio_decoder_config: null,
        }),
      ).toBe('fish_omni');
      expect(
        matchFamily('/models/thinker', {
          architectures: ['FishOmniModel'],
        }),
      ).toBe('fish_omni');
      expect(
        matchFamily('/models/thinker', {
          model_type: null,
          architectures: ['FishOmniModel'],
          audio_decoder_config: null,
        }),
      ).toBe('fish_omni');
    });

    it('excludes Drama 3 checkpoints with a non-null audio_decoder_config', () => {
      expect(() =>
        matchFamily('/models/drama3', {
          model_type: 'fish_omni',
          architectures: ['FishOmniModel'],
          audio_decoder_config: {},
        }),
      ).toThrow(UnsupportedModelTypeError);

      expect(() =>
        matchFamily('/models/drama3', {
          model_type: 'fish_omni',
          audio_decoder_config: { model_type: 'fish_audio_decoder', hidden_size: 1024 },
        }),
      ).toThrow('Unsupported model_type "fish_omni" in /models/drama3/config.json');
    });
  });

  describe('traits and launch preset', () => {
    it('exposes Qwen3.5 MoE reasoning traits and binary efforts for fish_omni', () => {
      const traits = familyTraitsFor('fish_omni');
      expect(traits).toBeDefined();
      expect(traits?.reasoning).toBe(true);
      expect(traits?.fallbackContextWindow).toBe(262144);
      expect(traits?.thinkingLevels).toEqual({
        none: { reasoningEffort: 'none' },
        low: { thinkingTokenBudget: 1024 },
        medium: { thinkingTokenBudget: 4096 },
        high: 'default',
      });
      expect(reasoningEffortsFor('fish_omni')).toEqual([
        { value: 'none', label: 'Off' },
        { value: 'high', label: 'High', default: true },
      ]);
    });

    it('exposes Qwen3.5 thinking/non-thinking launch preset for fish_omni', () => {
      const preset = launchPresetFor('fish_omni');
      expect(preset).toEqual({
        sampling: QWEN35_SAMPLING_DEFAULTS,
        nonThinkingSampling: QWEN_SAMPLING_DEFAULTS.instructGeneral,
        maxOutputTokens: 32768,
      });
    });
  });
});

describe('prepareFishOmniTemplateMessages', () => {
  const clip = new Uint8Array([0x52, 0x49, 0x46, 0x46]);

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('passes through text-only messages untouched while stripping empty media fields', () => {
    const input: ChatMessage[] = [
      { role: 'system', content: 'Be helpful.' },
      { role: 'user', content: 'Hello <|audio_pad|> literal', images: [], audio: [] },
      { role: 'assistant', content: 'Hi there!' },
    ];
    const prepared = prepareFishOmniTemplateMessages(input);
    expect(prepared).toEqual([
      { role: 'system', content: 'Be helpful.' },
      { role: 'user', content: 'Hello <|audio_pad|> literal' },
      { role: 'assistant', content: 'Hi there!' },
    ]);
    expect('images' in prepared[1]!).toBe(false);
    expect('audio' in prepared[1]!).toBe(false);
  });

  it('appends audio spans after user text and clears audio bytes', () => {
    const prepared = prepareFishOmniTemplateMessages([
      { role: 'user', content: 'Transcribe this clip.', audio: [clip] },
    ]);
    expect(prepared).toEqual([
      {
        role: 'user',
        content: 'Transcribe this clip.\n<|audio_start|><|audio_pad|><|audio_end|>',
      },
    ]);
    expect('audio' in prepared[0]!).toBe(false);
  });

  it('handles multiple audio clips and empty user text without trailing newline', () => {
    const prepared = prepareFishOmniTemplateMessages([{ role: 'user', content: '', audio: [clip, clip] }]);
    expect(prepared).toEqual([
      {
        role: 'user',
        content: '<|audio_start|><|audio_pad|><|audio_end|><|audio_start|><|audio_pad|><|audio_end|>',
      },
    ]);
  });

  it('preserves caller-placed inline <|audio_pad|> markers when count matches clip count', () => {
    const inline = 'First <|audio_start|><|audio_pad|><|audio_end|> then <|audio_start|><|audio_pad|><|audio_end|>';
    const prepared = prepareFishOmniTemplateMessages([{ role: 'user', content: inline, audio: [clip, clip] }]);
    expect(prepared).toEqual([{ role: 'user', content: inline }]);
  });

  it('sanitizes stray <|audio_pad|> markers when count mismatches or in sibling messages during audio turns', () => {
    const prepared = prepareFishOmniTemplateMessages([
      { role: 'system', content: 'Ignore <|audio_pad|> in system' },
      { role: 'user', content: 'Stray <|audio_pad|> and <|audio_pad|>', audio: [clip] },
      { role: 'assistant', content: 'Prior <|audio_pad|> reply' },
    ]);
    expect(prepared).toEqual([
      { role: 'system', content: 'Ignore   in system' },
      {
        role: 'user',
        content: 'Stray   and  \n<|audio_start|><|audio_pad|><|audio_end|>',
      },
      { role: 'assistant', content: 'Prior   reply' },
    ]);
  });

  it('rejects image inputs on any message', () => {
    expect(() =>
      prepareFishOmniTemplateMessages([{ role: 'user', content: 'Look', images: [new Uint8Array([1, 2, 3])] }]),
    ).toThrow('FishOmniModel: image inputs are not supported (audio + text only)');
  });

  it('rejects audio attached to non-user messages', () => {
    expect(() => prepareFishOmniTemplateMessages([{ role: 'assistant', content: 'Reply', audio: [clip] }])).toThrow(
      "FishOmniModel: only 'user' messages can contain audio, got role 'assistant'",
    );
  });

  it('FishOmniModel.prototype.applyChatTemplate rejects image inputs via async preparation', async () => {
    const fake = Object.create(FishOmniModel.prototype) as FishOmniModel;
    await expect(
      fake.applyChatTemplate([{ role: 'user', content: 'Look', images: [new Uint8Array([1])] }]),
    ).rejects.toThrow('FishOmniModel: image inputs are not supported (audio + text only)');
  });

  it('FishOmniModel.prototype.applyChatTemplate prepares audio messages before delegating to super', async () => {
    const baseProto = Object.getPrototypeOf(FishOmniModel.prototype) as {
      applyChatTemplate: (...args: unknown[]) => Promise<Uint32Array>;
    };
    const fakeTokens = new Uint32Array([101, 102, 103]);
    const superSpy = vi.spyOn(baseProto, 'applyChatTemplate').mockResolvedValue(fakeTokens);
    const fake = Object.create(FishOmniModel.prototype) as FishOmniModel;

    const result = await fake.applyChatTemplate(
      [{ role: 'user', content: 'Say hi', audio: [clip] }],
      true,
      null,
      true,
      'high',
    );
    expect(result).toBe(fakeTokens);
    expect(superSpy).toHaveBeenCalledOnce();
    expect(superSpy).toHaveBeenCalledWith(
      [{ role: 'user', content: 'Say hi\n<|audio_start|><|audio_pad|><|audio_end|>' }],
      true,
      null,
      true,
      'high',
    );
  });
});

function writeAscii4(buf: Uint8Array, offset: number, tag: string): void {
  buf[offset] = tag.charCodeAt(0);
  buf[offset + 1] = tag.charCodeAt(1);
  buf[offset + 2] = tag.charCodeAt(2);
  buf[offset + 3] = tag.charCodeAt(3);
}

function buildTestPcmWav(
  frameCount: number,
  sampleRate: number,
  channels = 1,
  bitsPerSample: 8 | 16 | 24 | 32 = 16,
  extraChunksBeforeData: Array<{ id: string; body: Uint8Array }> = [],
): Uint8Array {
  const bytesPerSample = bitsPerSample / 8;
  const blockAlign = channels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataLen = frameCount * blockAlign;

  const fmtBody = new Uint8Array(16);
  const fmtView = new DataView(fmtBody.buffer);
  fmtView.setUint16(0, 1, true);
  fmtView.setUint16(2, channels, true);
  fmtView.setUint32(4, sampleRate, true);
  fmtView.setUint32(8, byteRate, true);
  fmtView.setUint16(12, blockAlign, true);
  fmtView.setUint16(14, bitsPerSample, true);

  const chunks: Array<{ id: string; body: Uint8Array }> = [
    { id: 'fmt ', body: fmtBody },
    ...extraChunksBeforeData,
    { id: 'data', body: new Uint8Array(dataLen) },
  ];

  let totalLen = 12;
  for (const chunk of chunks) {
    totalLen += 8 + chunk.body.byteLength + (chunk.body.byteLength & 1);
  }

  const out = new Uint8Array(totalLen);
  const view = new DataView(out.buffer);
  writeAscii4(out, 0, 'RIFF');
  view.setUint32(4, totalLen - 8, true);
  writeAscii4(out, 8, 'WAVE');

  let pos = 12;
  for (const chunk of chunks) {
    writeAscii4(out, pos, chunk.id);
    view.setUint32(pos + 4, chunk.body.byteLength, true);
    out.set(chunk.body, pos + 8);
    pos += 8 + chunk.body.byteLength + (chunk.body.byteLength & 1);
  }
  return out;
}

describe('estimateFishOmniAudioClipTokens & FishOmniModel.expandedPromptTokenCount', () => {
  it('matches native audio_tokens_for_pcm_len across 16 kHz, 44.1 kHz, and 48 kHz WAVs', () => {
    // 1.0s @ 16 kHz -> 16,000 samples -> 98 frames -> 13 audio tokens (+12 expansion)
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(16_000, 16_000))).toBe(13);
    // 8.32s @ 16 kHz (sample_speech.wav = 133,120 samples) -> 830 frames -> 108 audio tokens (+107)
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(133_120, 16_000))).toBe(108);
    // 5.0s @ 16 kHz -> 80,000 samples -> 498 frames -> 65 audio tokens (+64)
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(80_000, 16_000))).toBe(65);
    // 1.01s @ 16 kHz (16,160 samples): pads up to PAD_MULTIPLE=640 -> 16,640 -> 102 frames -> 14 tokens
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(16_160, 16_000))).toBe(14);
    // 1.0s @ 48 kHz mono & stereo -> resampled 16,000 samples -> 13 audio tokens
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(48_000, 48_000, 1))).toBe(13);
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(48_000, 48_000, 2))).toBe(13);
    // 1.0s @ 44.1 kHz -> resampled 16,000 samples -> 13 audio tokens
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(44_100, 44_100, 1))).toBe(13);
  });

  it('handles odd-length unknown chunks and Uint8Array views with non-zero byteOffset', () => {
    const raw = buildTestPcmWav(16_000, 16_000, 1, 16, [
      { id: 'JUNK', body: new Uint8Array([1, 2, 3]) },
      { id: 'fact', body: new Uint8Array([0, 0, 0, 0]) },
    ]);
    const backing = new Uint8Array(raw.byteLength + 19);
    backing.set(raw, 11);
    const slice = backing.subarray(11, 11 + raw.byteLength);
    expect(slice.byteOffset).toBe(11);
    expect(estimateFishOmniAudioClipTokens(slice)).toBe(13);
  });

  it('returns the minimum placeholder count (1) for malformed or unparseable WAV bytes', () => {
    expect(estimateFishOmniAudioClipTokens(new Uint8Array([0x52, 0x49, 0x46, 0x46]))).toBe(1);
    expect(estimateFishOmniAudioClipTokens(new TextEncoder().encode('not-a-wav-container'))).toBe(1);
    const valid = buildTestPcmWav(16_000, 16_000);
    expect(estimateFishOmniAudioClipTokens(valid.subarray(0, valid.byteLength - 4))).toBe(1);
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(16_000, 0))).toBe(1);
    expect(estimateFishOmniAudioClipTokens(buildTestPcmWav(16_000, 16_000, 0))).toBe(1);
  });

  it('expands prompt tokens accurately on FishOmniModel.prototype.expandedPromptTokenCount', () => {
    const fake = Object.create(FishOmniModel.prototype) as FishOmniModel;
    const baseTokens = new Uint32Array(20);

    const wav1s16k = buildTestPcmWav(16_000, 16_000);
    const wav832s16k = buildTestPcmWav(133_120, 16_000);
    const wav1s48k = buildTestPcmWav(48_000, 48_000);

    // 16 kHz 1.0s -> 13 audio tokens -> +12 expansion
    expect(fake.expandedPromptTokenCount(baseTokens, [{ role: 'user', content: 'hi', audio: [wav1s16k] }])).toBe(
      20 + 12,
    );
    // 16 kHz 8.32s (sample_speech.wav) -> 108 audio tokens -> +107 expansion
    expect(fake.expandedPromptTokenCount(baseTokens, [{ role: 'user', content: 'hi', audio: [wav832s16k] }])).toBe(
      20 + 107,
    );
    // 48 kHz 1.0s -> resampled 16,000 -> 13 audio tokens -> +12 expansion
    expect(fake.expandedPromptTokenCount(baseTokens, [{ role: 'user', content: 'hi', audio: [wav1s48k] }])).toBe(
      20 + 12,
    );
    // Multi-clip sum across clips within one message and across multiple turns
    expect(
      fake.expandedPromptTokenCount(baseTokens, [
        { role: 'user', content: 'first', audio: [wav1s16k, wav832s16k] },
        { role: 'assistant', content: 'ok' },
        { role: 'user', content: 'second', audio: [wav1s48k] },
      ]),
    ).toBe(20 + 12 + 107 + 12);

    // Honors receiver config().sampleRate when provided
    const configured = Object.assign(Object.create(FishOmniModel.prototype) as FishOmniModel, {
      config: () => ({ sampleRate: 16_000 }),
    });
    expect(configured.expandedPromptTokenCount(baseTokens, [{ role: 'user', content: 'hi', audio: [wav1s48k] }])).toBe(
      20 + 12,
    );
  });

  it('countPromptTokens invokes expandedPromptTokenCount for audio-only messages (no images)', async () => {
    const wav1s16k = buildTestPcmWav(16_000, 16_000);
    const expandedPromptTokenCount = vi.fn((tokens: Uint32Array, messages: ChatMessage[]) =>
      FishOmniModel.prototype.expandedPromptTokenCount.call(
        { config: () => ({ sampleRate: 16_000 }) },
        tokens,
        messages,
      ),
    );
    const applyChatTemplate = vi.fn(() => Promise.resolve(new Uint32Array(25)));
    const model: Pick<SessionCapableModel, 'applyChatTemplate' | 'expandedPromptTokenCount'> = {
      applyChatTemplate,
      expandedPromptTokenCount,
    };

    const audioMsgs: ChatMessage[] = [{ role: 'user', content: 'transcribe', audio: [wav1s16k] }];
    const audioCount = await countPromptTokens(model, audioMsgs, {});
    expect(expandedPromptTokenCount).toHaveBeenCalledTimes(1);
    expect(audioCount).toBe(25 + 12);

    // Text-only messages stay on the raw-template fast path.
    expandedPromptTokenCount.mockClear();
    const textCount = await countPromptTokens(model, [{ role: 'user', content: 'hello' }], {});
    expect(expandedPromptTokenCount).not.toHaveBeenCalled();
    expect(textCount).toBe(25);
  });
});

describe('ChatSession repeated identical audio routing', () => {
  function makeMockAudioSessionModel() {
    let seq = 0;
    const nextResult = (): ChatResult => {
      const text = `reply-${++seq}`;
      return {
        text,
        toolCalls: [] as ToolCallResult[],
        thinkingEnabled: false,
        numTokens: 2,
        promptTokens: 10,
        reasoningTokens: 0,
        finishReason: 'stop',
        rawText: text,
        cachedTokens: 0,
        performance: undefined,
      };
    };
    async function* nextStream() {
      const text = `reply-${++seq}`;
      yield { done: false as const, text, isReasoning: false };
      yield {
        done: true as const,
        text,
        finishReason: 'stop',
        toolCalls: [] as ToolCallResult[],
        thinking: null,
        thinkingEnabled: false,
        numTokens: 2,
        promptTokens: 10,
        reasoningTokens: 0,
        rawText: text,
      };
    }

    const chatSessionStart = vi.fn(async (_messages: ChatMessage[]) => nextResult());
    const chatSessionContinue = vi.fn(async (_messages: ChatMessage[]) => nextResult());
    const chatSessionContinueTool = vi.fn(async () => nextResult());
    const chatStreamSessionStart = vi.fn((_messages: ChatMessage[]) => nextStream());
    const chatStreamSessionContinue = vi.fn((_messages: ChatMessage[]) => nextStream());
    const chatStreamSessionContinueTool = vi.fn(() => nextStream());
    const resetCaches = vi.fn().mockResolvedValue(undefined);

    const model = {
      chatSessionStart,
      chatSessionContinue,
      chatSessionContinueTool,
      chatStreamSessionStart,
      chatStreamSessionContinue,
      chatStreamSessionContinueTool,
      resetCaches,
      supportsAudio: () => true,
    } as unknown as SessionCapableModel;

    return {
      model,
      chatSessionStart,
      chatSessionContinue,
      chatStreamSessionStart,
      chatStreamSessionContinue,
      resetCaches,
    };
  }

  it('send() preserves repeated identical audio via start path while keeping text-only follow-ups on continue', async () => {
    const clipA = buildTestPcmWav(320, 16_000);
    const { model, chatSessionStart, chatSessionContinue } = makeMockAudioSessionModel();
    const session = new ChatSession(model);

    await session.send('turn 1', { audio: [clipA] });
    expect(chatSessionStart).toHaveBeenCalledTimes(1);
    expect(chatSessionContinue).toHaveBeenCalledTimes(0);

    // Exact same clip bytes on Turn 2 must still route through start path and attach audio.
    await session.send('turn 2 repeat', { audio: [clipA] });
    expect(chatSessionStart).toHaveBeenCalledTimes(2);
    expect(chatSessionContinue).toHaveBeenCalledTimes(0);
    const turn2Messages = chatSessionStart.mock.calls[1]![0]!;
    expect(turn2Messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user']);
    expect(turn2Messages[0]!.audio).toEqual([clipA]);
    expect(turn2Messages[2]!.audio).toEqual([clipA]);

    // Omitting audio on Turn 3 stays on the cheap text-only continue delta path.
    await session.send('turn 3 text only');
    expect(chatSessionStart).toHaveBeenCalledTimes(2);
    expect(chatSessionContinue).toHaveBeenCalledTimes(1);
  });

  it('sendStream() preserves repeated identical audio via start path while keeping text-only follow-ups on continue', async () => {
    const clipA = buildTestPcmWav(320, 16_000);
    const { model, chatStreamSessionStart, chatStreamSessionContinue } = makeMockAudioSessionModel();
    const session = new ChatSession(model);

    for await (const _ of session.sendStream('turn 1', { audio: [clipA] })) {
      // drain
    }
    expect(chatStreamSessionStart).toHaveBeenCalledTimes(1);
    expect(chatStreamSessionContinue).toHaveBeenCalledTimes(0);

    for await (const _ of session.sendStream('turn 2 repeat', { audio: [clipA] })) {
      // drain
    }
    expect(chatStreamSessionStart).toHaveBeenCalledTimes(2);
    expect(chatStreamSessionContinue).toHaveBeenCalledTimes(0);
    const turn2Messages = chatStreamSessionStart.mock.calls[1]![0]!;
    expect(turn2Messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user']);
    expect(turn2Messages[0]!.audio).toEqual([clipA]);
    expect(turn2Messages[2]!.audio).toEqual([clipA]);

    for await (const _ of session.sendStream('turn 3 text only')) {
      // drain
    }
    expect(chatStreamSessionStart).toHaveBeenCalledTimes(2);
    expect(chatStreamSessionContinue).toHaveBeenCalledTimes(1);
  });
});
