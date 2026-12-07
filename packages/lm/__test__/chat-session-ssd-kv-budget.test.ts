import type { ChatConfig, ChatMessage, ChatResult } from '@mlx-node/core';
import { describe, expect, it } from 'vite-plus/test';

import { ChatSession, type SessionCapableModel, type SessionContextLimits } from '../src/chat-session.js';
import type { ChatStreamEvent } from '../src/stream.js';

function makeChatResult(text = 'ok'): ChatResult {
  return {
    text,
    toolCalls: [],
    thinking: undefined,
    thinkingEnabled: false,
    numTokens: 4,
    promptTokens: 100,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: text,
    cachedTokens: 0,
  };
}

function makeDoneStreamEvent(text = 'ok'): ChatStreamEvent {
  return {
    done: true,
    text,
    toolCalls: [],
    thinking: null,
    thinkingEnabled: false,
    numTokens: 4,
    promptTokens: 100,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: text,
    cachedTokens: 0,
  };
}

class BudgetRecordingModel implements SessionCapableModel {
  limits: SessionContextLimits;
  readonly promptTokenCounts: number[] = [];
  readonly startConfigs: Array<ChatConfig | null | undefined> = [];
  readonly continueConfigs: Array<ChatConfig | null | undefined> = [];
  readonly streamStartConfigs: Array<ChatConfig | null | undefined> = [];
  readonly streamContinueConfigs: Array<ChatConfig | null | undefined> = [];

  constructor(limits: SessionContextLimits) {
    this.limits = limits;
  }

  applyChatTemplate(_messages: ChatMessage[]): Uint32Array {
    return new Uint32Array(this.promptTokenCounts.shift() ?? 100);
  }

  contextLimits(): SessionContextLimits {
    return this.limits;
  }

  async chatSessionStart(_messages: ChatMessage[], config?: ChatConfig | null): Promise<ChatResult> {
    this.startConfigs.push(config);
    return makeChatResult();
  }

  async chatSessionContinue(_messages: ChatMessage[], config?: ChatConfig | null): Promise<ChatResult> {
    this.continueConfigs.push(config);
    return makeChatResult();
  }

  async chatSessionContinueTool(_messages: ChatMessage[], config?: ChatConfig | null): Promise<ChatResult> {
    this.continueConfigs.push(config);
    return makeChatResult();
  }

  async *chatStreamSessionStart(_messages: ChatMessage[], config?: ChatConfig | null): AsyncGenerator<ChatStreamEvent> {
    this.streamStartConfigs.push(config);
    yield makeDoneStreamEvent();
  }

  async *chatStreamSessionContinue(
    _messages: ChatMessage[],
    config?: ChatConfig | null,
  ): AsyncGenerator<ChatStreamEvent> {
    this.streamContinueConfigs.push(config);
    yield makeDoneStreamEvent();
  }

  async *chatStreamSessionContinueTool(
    _messages: ChatMessage[],
    config?: ChatConfig | null,
  ): AsyncGenerator<ChatStreamEvent> {
    this.streamContinueConfigs.push(config);
    yield makeDoneStreamEvent();
  }

  resetCaches(): void {}
}

const REST_OF_WINDOW_LIMITS: SessionContextLimits = {
  trainedWindowTokens: 262144,
  effectiveWindowTokens: 262144,
  pagedBlockCapacity: 4096,
  pagedBlockSize: 64,
  restOfWindowOutputBudget: true,
  omittedBudgetIsRestOfWindow: true,
};

describe('ChatSession SSD KV output budget provenance (maxNewTokensIsDefault)', () => {
  it('marks omitted maxNewTokens as default on rest-of-window start and continue', async () => {
    const model = new BudgetRecordingModel(REST_OF_WINDOW_LIMITS);
    model.promptTokenCounts.push(120, 340);
    const session = new ChatSession(model);

    await session.send('first turn');
    await session.send('second turn');

    expect(model.startConfigs).toHaveLength(1);
    expect(model.startConfigs[0]?.maxNewTokens).toBe(262144 - 120);
    expect(model.startConfigs[0]?.maxNewTokensIsDefault).toBe(true);

    expect(model.continueConfigs).toHaveLength(1);
    expect(model.continueConfigs[0]?.maxNewTokens).toBe(262144 - 340);
    expect(model.continueConfigs[0]?.maxNewTokensIsDefault).toBe(true);
  });

  it('keeps explicit in-range maxNewTokens unmarked across start and continue', async () => {
    const model = new BudgetRecordingModel(REST_OF_WINDOW_LIMITS);
    model.promptTokenCounts.push(120, 340);
    const session = new ChatSession(model);

    await session.send('first turn', { config: { maxNewTokens: 120000 } });
    await session.send('second turn', { config: { maxNewTokens: 120000 } });

    expect(model.startConfigs[0]?.maxNewTokens).toBe(120000);
    expect(model.startConfigs[0]?.maxNewTokensIsDefault).toBeUndefined();

    expect(model.continueConfigs[0]?.maxNewTokens).toBe(120000);
    expect(model.continueConfigs[0]?.maxNewTokensIsDefault).toBeUndefined();
  });

  it('clamps explicitly oversized maxNewTokens to window minus prompt without setting maxNewTokensIsDefault', async () => {
    const model = new BudgetRecordingModel(REST_OF_WINDOW_LIMITS);
    model.promptTokenCounts.push(512, 1024);
    const session = new ChatSession(model);

    await session.send('first turn', { config: { maxNewTokens: 300000 } });
    await session.send('second turn', {
      config: { maxNewTokens: 300000, thinkingTokenBudget: 150000 },
    });

    expect(model.startConfigs[0]?.maxNewTokens).toBe(262144 - 512);
    expect(model.startConfigs[0]?.maxNewTokensIsDefault).toBeUndefined();

    expect(model.continueConfigs[0]?.maxNewTokens).toBe(262144 - 1024);
    expect(model.continueConfigs[0]?.maxNewTokensIsDefault).toBeUndefined();
  });

  it('clears maxNewTokensIsDefault when a per-turn call provides explicit maxNewTokens', async () => {
    const model = new BudgetRecordingModel(REST_OF_WINDOW_LIMITS);
    model.promptTokenCounts.push(100, 250);
    const session = new ChatSession(model, { defaultConfig: { temperature: 0.7 } });

    await session.send('turn with omitted budget');
    await session.send('turn with explicit budget', { config: { maxNewTokens: 150000 } });

    expect(model.startConfigs[0]?.maxNewTokens).toBe(262144 - 100);
    expect(model.startConfigs[0]?.maxNewTokensIsDefault).toBe(true);

    expect(model.continueConfigs[0]?.maxNewTokens).toBe(150000);
    expect(model.continueConfigs[0]?.maxNewTokensIsDefault).toBeUndefined();

    // Even if defaultConfig itself carried maxNewTokensIsDefault: true, an
    // explicit per-turn maxNewTokens override must clear the flag.
    const model2 = new BudgetRecordingModel(REST_OF_WINDOW_LIMITS);
    model2.promptTokenCounts.push(100);
    const session2 = new ChatSession(model2, {
      defaultConfig: { maxNewTokens: 262044, maxNewTokensIsDefault: true },
    });
    await session2.send('override default', { config: { maxNewTokens: 150000 } });
    expect(model2.startConfigs[0]?.maxNewTokens).toBe(150000);
    expect(model2.startConfigs[0]?.maxNewTokensIsDefault).toBeUndefined();
  });

  it('preserves maxNewTokensIsDefault across preflightContextCapacity and startFromHistory / sendStream', async () => {
    const model = new BudgetRecordingModel(REST_OF_WINDOW_LIMITS);
    // 1st count: preflightContextCapacity, 2nd count: startFromHistoryStream,
    // 3rd count: preflightPendingContextCapacity, 4th count: sendStream
    model.promptTokenCounts.push(200, 200, 450, 450);
    const session = new ChatSession(model);
    const initialMessages: ChatMessage[] = [{ role: 'user', content: 'hello' }];

    const preflightStart = await session.preflightContextCapacity(initialMessages);
    expect(preflightStart.maxNewTokens).toBe(262144 - 200);
    expect(preflightStart.maxNewTokensIsDefault).toBe(true);

    session.primeHistory(initialMessages);
    for await (const _event of session.startFromHistoryStream(preflightStart)) {
      // drain
    }
    expect(model.streamStartConfigs[0]?.maxNewTokens).toBe(262144 - 200);
    expect(model.streamStartConfigs[0]?.maxNewTokensIsDefault).toBe(true);

    const pending: ChatMessage = { role: 'user', content: 'follow-up' };
    const preflightContinue = await session.preflightPendingContextCapacity(pending);
    expect(preflightContinue.maxNewTokens).toBe(262144 - 450);
    expect(preflightContinue.maxNewTokensIsDefault).toBe(true);

    for await (const _event of session.sendStream(pending.content, { config: preflightContinue })) {
      // drain
    }
    expect(model.streamContinueConfigs[0]?.maxNewTokens).toBe(262144 - 450);
    expect(model.streamContinueConfigs[0]?.maxNewTokensIsDefault).toBe(true);
  });

  it('marks omitted tight-window clamps as default when omittedBudgetIsRestOfWindow is false', async () => {
    const restTightModel = new BudgetRecordingModel({
      trainedWindowTokens: 4096,
      effectiveWindowTokens: 4096,
      pagedBlockCapacity: 256,
      pagedBlockSize: 16,
      restOfWindowOutputBudget: true,
      omittedBudgetIsRestOfWindow: false,
    });
    // Prompt 3000 -> maxOutput 1096 < 2048 (clamped)
    // Prompt 100 -> maxOutput 3996 >= 2048 (native default left omitted)
    restTightModel.promptTokenCounts.push(3000, 100);
    const s1 = new ChatSession(restTightModel);
    const c1 = await s1.preflightContextCapacity([{ role: 'user', content: 'tight' }]);
    expect(c1.maxNewTokens).toBe(1096);
    expect(c1.maxNewTokensIsDefault).toBe(true);

    const c2 = await s1.preflightContextCapacity([{ role: 'user', content: 'roomy' }]);
    expect(c2.maxNewTokens).toBeUndefined();
    expect(c2.maxNewTokensIsDefault).toBeUndefined();

    const nonRestTightModel = new BudgetRecordingModel({
      trainedWindowTokens: 4096,
      effectiveWindowTokens: 4096,
      pagedBlockCapacity: 256,
      pagedBlockSize: 16,
      restOfWindowOutputBudget: false,
    });
    nonRestTightModel.promptTokenCounts.push(3000, 100);
    const s2 = new ChatSession(nonRestTightModel);
    const c3 = await s2.preflightContextCapacity([{ role: 'user', content: 'tight' }]);
    expect(c3.maxNewTokens).toBe(4096 - 3000 + 1);
    expect(c3.maxNewTokensIsDefault).toBe(true);

    const c4 = await s2.preflightContextCapacity([{ role: 'user', content: 'roomy' }]);
    expect(c4.maxNewTokens).toBeUndefined();
    expect(c4.maxNewTokensIsDefault).toBeUndefined();
  });
});
