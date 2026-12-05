/**
 * Coverage that the launch presets pin no repetition-cutoff fields, and that
 * the real `ChatSession.mergeConfig` neither injects nor drops them.
 */

import type { ChatConfig, ChatMessage, ChatResult, ToolCallResult } from '@mlx-node/core';
import type { SessionCapableModel } from '@mlx-node/lm/chat-session';
import {
  GEMMA4_SAMPLING_DEFAULTS,
  LFM2_SAMPLING_DEFAULTS,
  QWEN3_NON_THINKING_SAMPLING_DEFAULTS,
  QWEN35_SAMPLING_DEFAULTS,
  QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
  QWEN_SAMPLING_DEFAULTS,
  launchPresetFor,
} from '@mlx-node/lm/family-data';
import { ModelRegistry } from '@mlx-node/server';
import { describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

// Mock model: captures the merged ChatConfig ChatSession passes to
// chatSessionStart.

interface CapturingModel extends SessionCapableModel {
  lastStartConfig: ChatConfig | null | undefined;
  startCallCount: number;
}

function createCapturingModel(): CapturingModel {
  const emptyResult: ChatResult = {
    text: '',
    toolCalls: [] as ToolCallResult[],
    thinking: null,
    numTokens: 0,
    promptTokens: 0,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: '',
  } as unknown as ChatResult;

  // eslint-disable-next-line @typescript-eslint/require-await
  async function* emptyStream(): AsyncGenerator<Record<string, unknown>> {
    yield { done: true, text: '', finishReason: 'stop', toolCalls: [], numTokens: 0, promptTokens: 0 };
  }

  const model = {
    lastStartConfig: undefined as ChatConfig | null | undefined,
    startCallCount: 0,
    chatSessionStart: vi.fn(async (_messages: ChatMessage[], config?: ChatConfig | null) => {
      model.lastStartConfig = config;
      model.startCallCount += 1;
      return emptyResult;
    }),
    chatSessionContinue: vi.fn().mockResolvedValue(emptyResult),
    chatSessionContinueTool: vi.fn().mockResolvedValue(emptyResult),
    chatStreamSessionStart: vi.fn(() => emptyStream()),
    chatStreamSessionContinue: vi.fn(() => emptyStream()),
    chatStreamSessionContinueTool: vi.fn(() => emptyStream()),
    resetCaches: vi.fn().mockResolvedValue(undefined),
  };
  return model as unknown as CapturingModel;
}

describe('QWEN launch-preset repetition cutoff is default-off', () => {
  it('injects no cutoff fields on every Qwen launch entry (qwen3 / qwen3_5 / qwen3_5_moe)', () => {
    for (const key of ['qwen3', 'qwen3_5', 'qwen3_5_moe'] as const) {
      const sampling = launchPresetFor(key)!.sampling;
      expect(sampling.maxConsecutiveTokens).toBeUndefined();
      expect(sampling.maxNgramRepeats).toBeUndefined();
      expect(sampling.ngramSize).toBeUndefined();
    }
  });

  it('injects no cutoff fields on any of the four QWEN_SAMPLING_DEFAULTS variants', () => {
    for (const key of ['thinkingCoding', 'thinkingGeneral', 'instructGeneral', 'instructReasoning'] as const) {
      // Widen from the `as const` literal to ChatConfig so the now-removed
      // cutoff fields are optional-undefined accesses, not TS2339 errors.
      const sampling: ChatConfig = QWEN_SAMPLING_DEFAULTS[key];
      expect(sampling.maxConsecutiveTokens).toBeUndefined();
      expect(sampling.maxNgramRepeats).toBeUndefined();
      expect(sampling.ngramSize).toBeUndefined();
    }
  });

  it('leaves the existing sampling knobs intact (thinkingCoding spec)', () => {
    const s = QWEN_SAMPLING_DEFAULTS.thinkingCoding;
    expect(s.temperature).toBe(0.6);
    expect(s.topP).toBe(0.95);
    expect(s.topK).toBe(20);
    expect(s.minP).toBe(0);
    expect(s.presencePenalty).toBe(0);
    expect(s.repetitionPenalty).toBe(1);
  });
});

describe('Qwen4 / Qwen3.8-Flash-Next launch preset', () => {
  // Official model card, GGUF `general.sampling.*`, and Splash's QWEN_SAMPLING:
  // thinking 1.0 / 0.95 / 20 / presence 0; non-thinking 0.7 / 0.8 / 20 / presence 1.5.
  it('samples at thinking defaults and exposes official non-thinking defaults', () => {
    expect(launchPresetFor('qwen4_exp')!.sampling).toEqual({
      temperature: 1.0,
      topP: 0.95,
      topK: 20,
      minP: 0,
      presencePenalty: 0,
      repetitionPenalty: 1,
    });
    expect(launchPresetFor('qwen4_exp')!.nonThinkingSampling).toEqual(QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS);
    expect(launchPresetFor('qwen4_exp')!.nonThinkingSampling).toEqual({
      temperature: 0.7,
      topP: 0.8,
      topK: 20,
      minP: 0,
      presencePenalty: 1.5,
      repetitionPenalty: 1,
    });
  });
});

describe('official Qwen3 / Qwen3.5 / Gemma4 launch presets', () => {
  it('exposes official Gemma4 sampling defaults (temperature 1.0)', () => {
    expect(launchPresetFor('gemma4')!.sampling).toEqual({
      temperature: 1.0,
      topP: 0.95,
      topK: 64,
      minP: 0,
      presencePenalty: 0,
      repetitionPenalty: 1,
    });
  });

  it('exposes official Qwen3.5 / Qwen3.5 MoE thinking and non-thinking defaults', () => {
    for (const family of ['qwen3_5', 'qwen3_5_moe'] as const) {
      expect(launchPresetFor(family)!.sampling).toEqual(QWEN35_SAMPLING_DEFAULTS);
      expect(launchPresetFor(family)!.nonThinkingSampling).toEqual(QWEN_SAMPLING_DEFAULTS.instructGeneral);
    }
  });

  it('exposes official Qwen3 / Qwen3 MoE thinking and non-thinking defaults', () => {
    for (const family of ['qwen3', 'qwen3_moe'] as const) {
      expect(launchPresetFor(family)!.sampling).toEqual(QWEN_SAMPLING_DEFAULTS.thinkingCoding);
      expect(launchPresetFor(family)!.nonThinkingSampling).toEqual(QWEN3_NON_THINKING_SAMPLING_DEFAULTS);
    }
  });
});

describe('Hy4-flash launch preset', () => {
  // `generation_config.json` and the GGUF's `general.sampling.*`: 0.9 / 1.0, top_k off.
  it('samples at temperature 0.9, top_p 1.0, no top_k, no penalties', () => {
    expect(launchPresetFor('hy_v4_flash')!.sampling).toEqual({
      temperature: 0.9,
      topP: 1.0,
      minP: 0,
      presencePenalty: 0,
      repetitionPenalty: 1,
    });
  });
});

describe('scope lock: non-Qwen presets unchanged', () => {
  it('does not set the cutoff on the Gemma4 preset', () => {
    expect(GEMMA4_SAMPLING_DEFAULTS.maxConsecutiveTokens).toBeUndefined();
    expect(GEMMA4_SAMPLING_DEFAULTS.maxNgramRepeats).toBeUndefined();
    expect(GEMMA4_SAMPLING_DEFAULTS.ngramSize).toBeUndefined();
    expect(launchPresetFor('gemma4')!.sampling.maxConsecutiveTokens).toBeUndefined();
  });

  it('does not set the cutoff on the LFM2 preset', () => {
    expect(LFM2_SAMPLING_DEFAULTS.maxConsecutiveTokens).toBeUndefined();
    expect(LFM2_SAMPLING_DEFAULTS.maxNgramRepeats).toBeUndefined();
    expect(LFM2_SAMPLING_DEFAULTS.ngramSize).toBeUndefined();
    expect(launchPresetFor('lfm2')!.sampling.maxConsecutiveTokens).toBeUndefined();
  });
});

describe('repetition-cutoff handling through ChatSession.mergeConfig', () => {
  it('injects no repetition-cutoff fields when the per-request overlay omits them', async () => {
    const registry = new ModelRegistry();
    const model = createCapturingModel();
    registry.register('qwen35moe', model, { samplingDefaults: launchPresetFor('qwen3_5_moe')!.sampling });

    const sessionReg = registry.getSessionRegistry('qwen35moe')!;
    const { session } = sessionReg.getOrCreate(null, null);

    // Claude Code never sends these fields — overlay omits them.
    await session.send('hi');

    // Full shape: defaults + reuseCache, nothing else injected. The
    // preset carries no cutoff fields, so none appear here.
    expect(model.lastStartConfig).toEqual({
      ...launchPresetFor('qwen3_5_moe')!.sampling,
      cacheOwnerId: expect.any(String),
      reuseCache: true,
    });
    expect(model.lastStartConfig!.maxConsecutiveTokens).toBeUndefined();
    expect(model.lastStartConfig!.maxNgramRepeats).toBeUndefined();
    expect(model.lastStartConfig!.ngramSize).toBeUndefined();
  });

  it('lets a per-request override reach the model on maxConsecutiveTokens (opt-in)', async () => {
    const registry = new ModelRegistry();
    const model = createCapturingModel();
    registry.register('qwen35moe', model, { samplingDefaults: launchPresetFor('qwen3_5_moe')!.sampling });

    const sessionReg = registry.getSessionRegistry('qwen35moe')!;
    const { session } = sessionReg.getOrCreate(null, null);

    await session.send('hi', { config: { maxConsecutiveTokens: 32 } });

    expect(model.lastStartConfig!.maxConsecutiveTokens).toBe(32);
    // The preset contributes no n-gram fields, so they stay undefined.
    expect(model.lastStartConfig!.maxNgramRepeats).toBeUndefined();
    expect(model.lastStartConfig!.ngramSize).toBeUndefined();
  });
});
