import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Readable, Writable } from 'node:stream';

import type { ChatConfig, ChatResult } from '@mlx-node/core';
import { supportsAutomaticDFlash2, type LoadModelOptions, type ReasoningEffortOption } from '@mlx-node/lm';
import type { ChatStreamEvent, SessionCapableModel } from '@mlx-node/lm/chat-session';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { applyServerThinking, handleCreateMessage, type ServerThinking } from '../src/endpoints/messages.js';
import { createHandler, type PublicModelEntry } from '../src/handler.js';
import { AGENT_HOST_THINKING } from '../src/host/agent-thinking.js';
import { createInferenceHost } from '../src/host/index.js';
import {
  canonicalizeDefaultEffortForFingerprint,
  levelsFor,
  reasoningEffortsFor,
  thinkingFor,
} from '../src/host/thinking-levels.js';
import { ModelRegistry } from '../src/registry.js';
import { QUARANTINE_MESSAGE, TurnJournal } from '../src/turn-journal.js';

vi.mock('@mlx-node/lm/chat-session', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@mlx-node/lm/chat-session')>();
  const pathByModel = new WeakMap<object, string>();
  return {
    ...actual,
    getLoadedModelPath: (model: object) => pathByModel.get(model) ?? actual.getLoadedModelPath(model),
    __setMockModelPath: (model: object, modelPath: string) => {
      pathByModel.set(model, modelPath);
    },
  };
});

import * as chatSessionModule from '@mlx-node/lm/chat-session';

const setMockModelPath = (chatSessionModule as unknown as { __setMockModelPath: (m: object, p: string) => void })
  .__setMockModelPath;

const MUSE_15_TEMPLATE =
  "{%- set reasoning_effort_map = {'low': 1, 'medium': 2, 'high': 3, 'xhigh': 4} -%}{%- set effort = reasoning_effort|default('xhigh') -%}";
const MUSE_10_TEMPLATE = '{%- if add_generation_prompt -%}<|thought|>{%- endif -%}';

const MUSE_15_CHECKPOINT_EFFORTS: readonly ReasoningEffortOption[] = [
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
  { value: 'xhigh', label: 'X-High', default: true },
];

const MUSE_10_CHECKPOINT_EFFORTS: readonly ReasoningEffortOption[] = [
  { value: 'none', label: 'Off' },
  { value: 'low', label: 'Low' },
  { value: 'high', label: 'High', default: true },
];

function createMockRes() {
  let body = '';
  const headers = new Map<string, string>();
  let statusCode = 200;
  const writable = new Writable({
    write(chunk, _encoding, callback) {
      body += Buffer.isBuffer(chunk) ? chunk.toString('utf8') : String(chunk);
      callback();
    },
  }) as Writable & Record<string, unknown>;
  writable.on('error', () => {});
  writable.statusCode = 200;
  writable.headersSent = false;
  writable.socket = null;
  writable.setHeader = (name: string, value: string) => {
    headers.set(name.toLowerCase(), value);
    return writable;
  };
  writable.getHeader = (name: string) => headers.get(name.toLowerCase());
  writable.writeHead = (code: number, hdrs?: Record<string, string>) => {
    statusCode = code;
    writable.statusCode = code;
    writable.headersSent = true;
    if (hdrs) {
      for (const [k, v] of Object.entries(hdrs)) headers.set(k.toLowerCase(), v);
    }
    return writable;
  };
  writable.addTrailers = () => {};
  return { res: writable as unknown as ServerResponse, getBody: () => body, getStatus: () => statusCode };
}

interface ParsedSSEEvent {
  event: string;
  data: Record<string, unknown>;
}

function parseSSE(raw: string): ParsedSSEEvent[] {
  const out: ParsedSSEEvent[] = [];
  for (const frame of raw.split('\n\n')) {
    const trimmed = frame.trim();
    if (!trimmed) continue;
    let event = '';
    let dataStr = '';
    for (const line of trimmed.split('\n')) {
      if (line.startsWith('event: ')) event = line.slice('event: '.length);
      else if (line.startsWith('data: ')) dataStr += line.slice('data: '.length);
    }
    if (event && dataStr) out.push({ event, data: JSON.parse(dataStr) as Record<string, unknown> });
  }
  return out;
}

function collectValidBlocks(events: ParsedSSEEvent[]) {
  const open = new Map<number, { type: string; text: string }>();
  const closed: Array<{ index: number; type: string; text: string }> = [];
  let expectedIndex = 0;

  for (const ev of events) {
    if (ev.event === 'content_block_start') {
      expect(open.size).toBe(0);
      const index = ev.data.index as number;
      expect(index).toBe(expectedIndex++);
      const block = ev.data.content_block as { type: string };
      open.set(index, { type: block.type, text: '' });
    } else if (ev.event === 'content_block_delta') {
      const index = ev.data.index as number;
      const cur = open.get(index);
      expect(cur).toBeDefined();
      const delta = ev.data.delta as { type: string; text?: string; thinking?: string; partial_json?: string };
      if (delta.type === 'text_delta') cur!.text += delta.text ?? '';
      else if (delta.type === 'thinking_delta') cur!.text += delta.thinking ?? '';
      else if (delta.type === 'input_json_delta') cur!.text += delta.partial_json ?? '';
    } else if (ev.event === 'content_block_stop') {
      const index = ev.data.index as number;
      const cur = open.get(index);
      expect(cur).toBeDefined();
      open.delete(index);
      closed.push({ index, ...cur! });
    }
  }
  expect(open.size).toBe(0);
  return closed;
}

function createStreamModel(events: ChatStreamEvent[]): SessionCapableModel {
  async function* gen() {
    for (const ev of events) yield ev;
  }
  return {
    chatSessionStart: vi.fn(),
    chatSessionContinue: vi.fn(),
    chatSessionContinueTool: vi.fn(),
    chatStreamSessionStart: vi.fn(() => gen()),
    chatStreamSessionContinue: vi.fn(() => gen()),
    chatStreamSessionContinueTool: vi.fn(() => gen()),
    resetCaches: vi.fn().mockResolvedValue(undefined),
  } as unknown as SessionCapableModel;
}

function createSyncRecordingModel(recorded: ChatConfig[]): SessionCapableModel {
  const result: ChatResult = {
    text: 'ok',
    toolCalls: [],
    thinking: undefined,
    thinkingEnabled: true,
    numTokens: 1,
    promptTokens: 2,
    cachedTokens: 0,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: 'ok',
  };
  const proto = { constructor: { name: 'MuseGlimmerModel' } };
  const base = {
    chatSessionStart: vi.fn(async (_messages: unknown, config?: ChatConfig | null) => {
      recorded.push({ ...config });
      return result;
    }),
    chatSessionContinue: vi.fn(async (_messages: unknown, config?: ChatConfig | null) => {
      recorded.push({ ...config });
      return result;
    }),
    chatSessionContinueTool: vi.fn().mockResolvedValue(result),
    resetCaches: vi.fn().mockResolvedValue(undefined),
  };
  return Object.assign(Object.create(proto), base) as unknown as SessionCapableModel;
}

const tempDirs: string[] = [];
afterEach(() => {
  for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

describe('streaming /v1/messages done-only Muse-Glimmer thinking', () => {
  it('emits a valid thinking content block after streamed text when event.thinking arrives only on done', async () => {
    const registry = new ModelRegistry();
    registry.register(
      'muse',
      createStreamModel([
        { done: false, text: 'The answer is ', isReasoning: false },
        { done: false, text: '42.', isReasoning: false },
        {
          done: true,
          text: '',
          rawText: 'The answer is 42.',
          thinking: 'Step 1: compute 6 * 7 = 42.',
          thinkingEnabled: true,
          finishReason: 'stop',
          toolCalls: [],
          numTokens: 12,
          promptTokens: 4,
          reasoningTokens: 7,
          cachedTokens: 0,
        },
      ]),
    );

    const { res, getBody } = createMockRes();
    await handleCreateMessage(
      res,
      { model: 'muse', messages: [{ role: 'user', content: '6*7?' }], max_tokens: 64, stream: true },
      registry,
    );

    const events = parseSSE(getBody());
    expect(events[events.length - 1]!.event).toBe('message_stop');
    const blocks = collectValidBlocks(events);
    expect(blocks).toEqual([
      { index: 0, type: 'text', text: 'The answer is 42.' },
      { index: 1, type: 'thinking', text: 'Step 1: compute 6 * 7 = 42.' },
    ]);
  });

  it('emits thinking before tool_use when done carries thinking + tool_use with no prior text deltas', async () => {
    const registry = new ModelRegistry();
    registry.register(
      'muse',
      createStreamModel([
        {
          done: true,
          text: '',
          rawText: '',
          thinking: 'Let me check the weather first.',
          thinkingEnabled: true,
          finishReason: 'tool_calls',
          toolCalls: [
            { status: 'ok', id: 'call_w1', name: 'get_weather', arguments: '{"city":"Tokyo"}', rawContent: '' },
          ],
          numTokens: 10,
          promptTokens: 5,
          reasoningTokens: 6,
          cachedTokens: 0,
        },
      ]),
    );

    const { res, getBody } = createMockRes();
    await handleCreateMessage(
      res,
      {
        model: 'muse',
        messages: [{ role: 'user', content: 'Weather in Tokyo?' }],
        max_tokens: 64,
        stream: true,
        tools: [{ name: 'get_weather', input_schema: { type: 'object', properties: { city: { type: 'string' } } } }],
      },
      registry,
    );

    const events = parseSSE(getBody());
    expect(events[events.length - 1]!.event).toBe('message_stop');
    const blocks = collectValidBlocks(events);
    expect(blocks).toEqual([
      { index: 0, type: 'thinking', text: 'Let me check the weather first.' },
      { index: 1, type: 'tool_use', text: '{"city":"Tokyo"}' },
    ]);
  });

  it('respects thinking.display=omitted and never duplicates streamed thinking deltas', async () => {
    const registry = new ModelRegistry();
    registry.register(
      'muse-omitted',
      createStreamModel([
        { done: false, text: 'Visible', isReasoning: false },
        {
          done: true,
          text: '',
          rawText: 'Visible',
          thinking: 'Hidden thought',
          thinkingEnabled: true,
          finishReason: 'stop',
          toolCalls: [],
          numTokens: 4,
          promptTokens: 2,
          reasoningTokens: 2,
          cachedTokens: 0,
        },
      ]),
    );
    registry.register(
      'streamed-thinking',
      createStreamModel([
        { done: false, text: 'Delta thought', isReasoning: true },
        { done: false, text: 'Answer', isReasoning: false },
        {
          done: true,
          text: 'Answer',
          rawText: 'Answer',
          thinking: 'Delta thought',
          thinkingEnabled: true,
          finishReason: 'stop',
          toolCalls: [],
          numTokens: 4,
          promptTokens: 2,
          reasoningTokens: 2,
          cachedTokens: 0,
        },
      ]),
    );

    const omitted = createMockRes();
    await handleCreateMessage(
      omitted.res,
      {
        model: 'muse-omitted',
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 32,
        stream: true,
        thinking: { type: 'adaptive', display: 'omitted' },
      },
      registry,
    );
    expect(collectValidBlocks(parseSSE(omitted.getBody()))).toEqual([{ index: 0, type: 'text', text: 'Visible' }]);

    const streamed = createMockRes();
    await handleCreateMessage(
      streamed.res,
      { model: 'streamed-thinking', messages: [{ role: 'user', content: 'hi' }], max_tokens: 32, stream: true },
      registry,
    );
    expect(collectValidBlocks(parseSSE(streamed.getBody()))).toEqual([
      { index: 0, type: 'thinking', text: 'Delta thought' },
      { index: 1, type: 'text', text: 'Answer' },
    ]);
  });
});

describe('Muse-Glimmer 1.5 vs 1.0 thinking levels and server thinking budget', () => {
  it('offers low/medium/high/max (default max, no none) without a 256 cap for Muse-Glimmer 1.5 while preserving 1.0', () => {
    expect(levelsFor('muse_glimmer', MUSE_15_CHECKPOINT_EFFORTS)).toEqual({
      levels: ['low', 'medium', 'high', 'max'],
      default: 'max',
    });
    expect(reasoningEffortsFor('muse_glimmer', MUSE_15_CHECKPOINT_EFFORTS)).toEqual([
      { value: 'low', label: 'Low' },
      { value: 'medium', label: 'Medium' },
      { value: 'high', label: 'High' },
      { value: 'max', label: 'Max', default: true },
    ]);
    expect(thinkingFor('muse_glimmer', 'low', MUSE_15_CHECKPOINT_EFFORTS)).toEqual({ reasoningEffort: 'low' });
    expect(thinkingFor('muse_glimmer', 'medium', MUSE_15_CHECKPOINT_EFFORTS)).toEqual({ reasoningEffort: 'medium' });
    expect(thinkingFor('muse_glimmer', 'high', MUSE_15_CHECKPOINT_EFFORTS)).toEqual({ reasoningEffort: 'high' });
    expect(thinkingFor('muse_glimmer', 'max', MUSE_15_CHECKPOINT_EFFORTS)).toEqual({});
    expect(thinkingFor('muse_glimmer', 'xhigh', MUSE_15_CHECKPOINT_EFFORTS)).toBeNull();
    expect(thinkingFor('muse_glimmer', 'none', MUSE_15_CHECKPOINT_EFFORTS)).toBeNull();

    // Fingerprint canonicalization strips only a checkpoint's native default effort without mutating input.
    const xhighCfg: ChatConfig = { reasoningEffort: 'xhigh', thinkingTokenBudget: 12_000, includeReasoning: false };
    expect(canonicalizeDefaultEffortForFingerprint(xhighCfg, 'muse_glimmer', MUSE_15_CHECKPOINT_EFFORTS)).toEqual({
      thinkingTokenBudget: 12_000,
      includeReasoning: false,
    });
    expect(xhighCfg.reasoningEffort).toBe('xhigh');
    expect(
      canonicalizeDefaultEffortForFingerprint({ reasoningEffort: 'high' }, 'muse_glimmer', MUSE_15_CHECKPOINT_EFFORTS),
    ).toEqual({ reasoningEffort: 'high' });
    expect(
      canonicalizeDefaultEffortForFingerprint({ reasoningEffort: 'xhigh' }, 'muse_glimmer', MUSE_10_CHECKPOINT_EFFORTS),
    ).toEqual({ reasoningEffort: 'xhigh' });
    expect(
      canonicalizeDefaultEffortForFingerprint({ reasoningEffort: 'xhigh' }, undefined, MUSE_15_CHECKPOINT_EFFORTS),
    ).toEqual({ reasoningEffort: 'xhigh' });
    expect(
      canonicalizeDefaultEffortForFingerprint({ reasoningEffort: 'xhigh' }, 'gemma4', MUSE_15_CHECKPOINT_EFFORTS),
    ).toEqual({ reasoningEffort: 'xhigh' });

    // Muse-Glimmer 1.0 (absent or 1.0 checkpoint efforts) keeps 256-token low budget and default high.
    expect(levelsFor('muse_glimmer')).toEqual({ levels: ['low', 'high'], default: 'high' });
    expect(levelsFor('muse_glimmer', MUSE_10_CHECKPOINT_EFFORTS)).toEqual({ levels: ['low', 'high'], default: 'high' });
    expect(thinkingFor('muse_glimmer', 'high', MUSE_10_CHECKPOINT_EFFORTS)).toEqual({});
    expect(thinkingFor('muse_glimmer', 'xhigh', MUSE_10_CHECKPOINT_EFFORTS)).toBeNull();
    expect(thinkingFor('muse_glimmer', 'low', MUSE_10_CHECKPOINT_EFFORTS)).toEqual({
      reasoningEffort: 'low',
      thinkingTokenBudget: 256,
    });
  });

  it('does not force a 256-token budget cap on Muse-Glimmer 1.5 low in applyServerThinking or handleCreateMessage', async () => {
    const host: ServerThinking = {
      tokenBudget: AGENT_HOST_THINKING.tokenBudget,
      cycleGuard: AGENT_HOST_THINKING.cycleGuard,
      endText: AGENT_HOST_THINKING.endText,
    };
    const hostWithLevels: ServerThinking = {
      ...host,
      levelsFamily: () => 'muse_glimmer',
    };

    // Pure applyServerThinking check
    expect(applyServerThinking({ reasoningEffort: 'low' }, host, 'muse_glimmer', undefined, true).config).toMatchObject(
      {
        reasoningEffort: 'low',
        thinkingTokenBudget: AGENT_HOST_THINKING.tokenBudget,
      },
    );
    expect(
      applyServerThinking({ reasoningEffort: 'low' }, host, 'muse_glimmer', undefined, false).config,
    ).toMatchObject({
      reasoningEffort: 'low',
      thinkingTokenBudget: 256,
    });

    // End-to-end ModelRegistry + handleCreateMessage check with real on-disk chat templates
    const root = mkdtempSync(join(tmpdir(), 'mlx-muse15-reg-'));
    tempDirs.push(root);
    const dir15 = join(root, 'Muse-Glimmer-1.5-30B-INT4');
    const dir10 = join(root, 'Muse-Glimmer-30B');
    mkdirSync(dir15, { recursive: true });
    mkdirSync(dir10, { recursive: true });
    writeFileSync(join(dir15, 'chat_template.jinja'), MUSE_15_TEMPLATE);
    writeFileSync(join(dir10, 'chat_template.jinja'), MUSE_10_TEMPLATE);

    const configs15: ChatConfig[] = [];
    const configs10: ChatConfig[] = [];
    const model15 = createSyncRecordingModel(configs15);
    const model10 = createSyncRecordingModel(configs10);
    setMockModelPath(model15, dir15);
    setMockModelPath(model10, dir10);

    const registry = new ModelRegistry();
    registry.register('muse-15', model15);
    registry.register('muse-10', model10);

    expect(registry.reasoningEfforts('muse-15')).toEqual(MUSE_15_CHECKPOINT_EFFORTS);
    expect(registry.reasoningEfforts('muse-10')).toEqual(MUSE_10_CHECKPOINT_EFFORTS);

    // Muse-Glimmer 1.5 with thinkingLevels OFF and ON: low never gets forced 256 cap; high stays high; max clears to default xhigh.
    for (const server of [host, hostWithLevels]) {
      const { res } = createMockRes();
      await handleCreateMessage(
        res,
        {
          model: 'muse-15',
          messages: [{ role: 'user', content: 'hi' }],
          max_tokens: 32,
          extra_body: { reasoning_effort: 'low' },
        },
        registry,
        undefined,
        undefined,
        undefined,
        undefined,
        server,
      );
      expect(configs15.at(-1)?.reasoningEffort).toBe('low');
      expect(configs15.at(-1)?.thinkingTokenBudget).toBe(AGENT_HOST_THINKING.tokenBudget);
    }

    // With thinkingLevels ON: high stays explicit 'high' (not cleared to default xhigh), max clears to default (xhigh).
    const highRes = createMockRes();
    await handleCreateMessage(
      highRes.res,
      {
        model: 'muse-15',
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 32,
        extra_body: { reasoning_effort: 'high' },
      },
      registry,
      undefined,
      undefined,
      undefined,
      undefined,
      hostWithLevels,
    );
    expect(configs15.at(-1)?.reasoningEffort).toBe('high');

    const maxRes = createMockRes();
    await handleCreateMessage(
      maxRes.res,
      {
        model: 'muse-15',
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 32,
        extra_body: { reasoning_effort: 'max' },
      },
      registry,
      undefined,
      undefined,
      undefined,
      undefined,
      hostWithLevels,
    );
    expect(configs15.at(-1)?.reasoningEffort).toBeUndefined();

    const xhighRes = createMockRes();
    await handleCreateMessage(
      xhighRes.res,
      {
        model: 'muse-15',
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 32,
        extra_body: { reasoning_effort: 'xhigh' },
      },
      registry,
      undefined,
      undefined,
      undefined,
      undefined,
      hostWithLevels,
    );
    expect(configs15.at(-1)?.reasoningEffort).toBe('xhigh');
    expect(configs15.at(-1)?.thinkingTokenBudget).toBe(AGENT_HOST_THINKING.tokenBudget);

    // Explicit `xhigh` with `thinking: { type: 'disabled' }` preserves `reasoningEffort: 'xhigh'`,
    // `includeReasoning: false`, and the host thinking budget instead of collapsing to `'none'`.
    const disabledXhighRes = createMockRes();
    await handleCreateMessage(
      disabledXhighRes.res,
      {
        model: 'muse-15',
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 32,
        thinking: { type: 'disabled' },
        extra_body: { reasoning_effort: 'xhigh' },
      },
      registry,
      undefined,
      undefined,
      undefined,
      undefined,
      hostWithLevels,
    );
    expect(configs15.at(-1)?.reasoningEffort).toBe('xhigh');
    expect(configs15.at(-1)?.includeReasoning).toBe(false);
    expect(configs15.at(-1)?.thinkingTokenBudget).toBe(AGENT_HOST_THINKING.tokenBudget);
    expect(configs15.at(-1)?.thinkingCycleGuard).toBe(true);
    expect(configs15.at(-1)?.thinkingEndText).toBe(AGENT_HOST_THINKING.endText);

    // By contrast, `thinking: { type: 'disabled' }` alone or with wire-alias `max` resolves to `'none'` without host budget.
    for (const extraBody of [undefined, { reasoning_effort: 'max' }]) {
      const disabledRes = createMockRes();
      await handleCreateMessage(
        disabledRes.res,
        {
          model: 'muse-15',
          messages: [{ role: 'user', content: 'hi' }],
          max_tokens: 32,
          thinking: { type: 'disabled' },
          ...(extraBody !== undefined ? { extra_body: extraBody } : {}),
        },
        registry,
        undefined,
        undefined,
        undefined,
        undefined,
        hostWithLevels,
      );
      expect(configs15.at(-1)?.reasoningEffort).toBe('none');
      expect(configs15.at(-1)?.includeReasoning).toBe(false);
      expect(configs15.at(-1)?.thinkingTokenBudget).toBeUndefined();
    }

    // Muse-Glimmer 1.0 keeps its 256-token cap on low under both host and hostWithLevels.
    for (const server of [host, hostWithLevels]) {
      const { res } = createMockRes();
      await handleCreateMessage(
        res,
        {
          model: 'muse-10',
          messages: [{ role: 'user', content: 'hi' }],
          max_tokens: 32,
          extra_body: { reasoning_effort: 'low' },
        },
        registry,
        undefined,
        undefined,
        undefined,
        undefined,
        server,
      );
      expect(configs10.at(-1)?.reasoningEffort).toBe('low');
      expect(configs10.at(-1)?.thinkingTokenBudget).toBe(256);
    }
  });

  it('computes checkpoint-aware crash-quarantine fingerprints for Muse-Glimmer 1.5 vs 1.0 under thinkingLevels', async () => {
    const journalDir = mkdtempSync(join(tmpdir(), 'mlx-muse15-journal-'));
    tempDirs.push(journalDir);

    const makePostReq = (payload: unknown): IncomingMessage => {
      const raw = JSON.stringify(payload);
      const stream = Readable.from([Buffer.from(raw, 'utf8')]) as IncomingMessage;
      stream.method = 'POST';
      stream.url = '/v1/messages';
      stream.headers = { 'content-type': 'application/json' };
      return stream;
    };

    const listedModels: PublicModelEntry[] = [
      {
        id: 'Muse-Glimmer-1.5-30B-INT4',
        object: 'model',
        created: 0,
        owned_by: 'mlx-node',
        model_family: 'muse_glimmer',
        reasoning_efforts: MUSE_15_CHECKPOINT_EFFORTS,
      },
      {
        id: 'Muse-Glimmer-30B',
        object: 'model',
        created: 0,
        owned_by: 'mlx-node',
        model_family: 'muse_glimmer',
        reasoning_efforts: MUSE_10_CHECKPOINT_EFFORTS,
      },
    ];

    // Capture the exact preflight fingerprint written to TurnJournal on dispatch for a given request.
    const captureFingerprint = async (
      modelId: string,
      extraBody?: Record<string, unknown>,
      extraFields?: Record<string, unknown>,
    ): Promise<string> => {
      const dir = mkdtempSync(join(tmpdir(), 'mlx-muse15-fp-'));
      tempDirs.push(dir);
      const seenFingerprints: string[] = [];
      const journal = new TurnJournal({ dir, quarantined: new Set() });
      const origBegin = journal.begin.bind(journal);
      journal.begin = (fp: string) => {
        seenFingerprints.push(fp);
        const end = origBegin(fp);
        expect(readdirSync(dir).map((f) => readFileSync(join(dir, f), 'utf8'))).toContain(fp);
        return end;
      };

      const registry = new ModelRegistry();
      const recorded: ChatConfig[] = [];
      const model = createSyncRecordingModel(recorded);
      const modelRoot = mkdtempSync(join(tmpdir(), 'mlx-muse15-m-'));
      tempDirs.push(modelRoot);
      writeFileSync(
        join(modelRoot, 'chat_template.jinja'),
        modelId.includes('1.5') ? MUSE_15_TEMPLATE : MUSE_10_TEMPLATE,
      );
      setMockModelPath(model, modelRoot);
      registry.register(modelId, model);

      const handler = createHandler(registry, {
        store: null,
        listModels: () => listedModels,
        thinkingLevels: true,
        thinkingTokenBudget: AGENT_HOST_THINKING.tokenBudget,
        turnJournal: journal,
      });
      const { res, getStatus } = createMockRes();
      await handler(
        makePostReq({
          model: modelId,
          messages: [{ role: 'user', content: 'ping' }],
          max_tokens: 32,
          ...extraFields,
          ...(extraBody !== undefined ? { extra_body: extraBody } : {}),
        }),
        res,
      );
      expect(getStatus()).toBe(200);
      expect(seenFingerprints).toHaveLength(1);
      return seenFingerprints[0]!;
    };

    // Muse-Glimmer 1.5: omitted, `max` (wire alias), and `xhigh` (native default) share one fingerprint;
    // `high`, `medium`, `low`, explicit thinking budgets, and `thinking: { type: 'disabled' }` variants stay distinct.
    const fp15Omitted = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4');
    const fp15Max = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4', { reasoning_effort: 'max' });
    const fp15Xhigh = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4', { reasoning_effort: 'xhigh' });
    const fp15High = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4', { reasoning_effort: 'high' });
    const fp15Medium = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4', { reasoning_effort: 'medium' });
    const fp15Low = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4', { reasoning_effort: 'low' });
    const fp15LowBudget256 = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4', {
      reasoning_effort: 'low',
      thinking_budget: 256,
    });
    const fp15XhighBudget256 = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4', {
      reasoning_effort: 'xhigh',
      thinking_budget: 256,
    });
    const fp15Disabled = await captureFingerprint('Muse-Glimmer-1.5-30B-INT4', undefined, {
      thinking: { type: 'disabled' },
    });
    const fp15DisabledMax = await captureFingerprint(
      'Muse-Glimmer-1.5-30B-INT4',
      { reasoning_effort: 'max' },
      { thinking: { type: 'disabled' } },
    );
    const fp15DisabledXhigh = await captureFingerprint(
      'Muse-Glimmer-1.5-30B-INT4',
      { reasoning_effort: 'xhigh' },
      { thinking: { type: 'disabled' } },
    );
    expect(fp15Max).toBe(fp15Omitted);
    expect(fp15Xhigh).toBe(fp15Omitted);
    expect(fp15High).not.toBe(fp15Omitted);
    expect(fp15Medium).not.toBe(fp15Omitted);
    expect(fp15Low).not.toBe(fp15Omitted);
    expect(fp15Low).not.toBe(fp15LowBudget256);
    expect(fp15XhighBudget256).not.toBe(fp15Omitted);
    expect(fp15DisabledXhigh).not.toBe(fp15Disabled);
    expect(fp15DisabledXhigh).not.toBe(fp15DisabledMax);
    expect(fp15DisabledXhigh).not.toBe(fp15Xhigh);
    expect(fp15DisabledXhigh).not.toBe(fp15Omitted);

    // Verify pre-load quarantine refusal BEFORE resolveModel runs (unloaded registry after crash restart):
    // Quarantining omitted refuses BOTH `max` and native `xhigh` (before load) while allowing `high` to reach resolveModel.
    const emptyRegistry = new ModelRegistry();
    const resolveCalls: string[] = [];
    const unloadedHandler = createHandler(emptyRegistry, {
      store: null,
      listModels: () => listedModels,
      thinkingLevels: true,
      thinkingTokenBudget: AGENT_HOST_THINKING.tokenBudget,
      turnJournal: new TurnJournal({ dir: journalDir, quarantined: new Set([fp15Omitted]) }),
      resolveModel: async (name) => {
        resolveCalls.push(name);
      },
    });

    const maxRefused = createMockRes();
    await unloadedHandler(
      makePostReq({
        model: 'Muse-Glimmer-1.5-30B-INT4',
        messages: [{ role: 'user', content: 'ping' }],
        max_tokens: 32,
        extra_body: { reasoning_effort: 'max' },
      }),
      maxRefused.res,
    );
    expect(maxRefused.getStatus()).toBe(400);
    expect(maxRefused.getBody()).toContain(QUARANTINE_MESSAGE);
    expect(resolveCalls).toEqual([]);

    const xhighRefused = createMockRes();
    await unloadedHandler(
      makePostReq({
        model: 'Muse-Glimmer-1.5-30B-INT4',
        messages: [{ role: 'user', content: 'ping' }],
        max_tokens: 32,
        extra_body: { reasoning_effort: 'xhigh' },
      }),
      xhighRefused.res,
    );
    expect(xhighRefused.getStatus()).toBe(400);
    expect(xhighRefused.getBody()).toContain(QUARANTINE_MESSAGE);
    expect(resolveCalls).toEqual([]);

    // Symmetric cross-quarantine: quarantining native `xhigh` refuses omitted and `max` before load.
    const xhighQuarantineResolveCalls: string[] = [];
    const xhighQuarantinedHandler = createHandler(emptyRegistry, {
      store: null,
      listModels: () => listedModels,
      thinkingLevels: true,
      thinkingTokenBudget: AGENT_HOST_THINKING.tokenBudget,
      turnJournal: new TurnJournal({ dir: journalDir, quarantined: new Set([fp15Xhigh]) }),
      resolveModel: async (name) => {
        xhighQuarantineResolveCalls.push(name);
      },
    });
    for (const extraBody of [undefined, { reasoning_effort: 'max' }]) {
      const refused = createMockRes();
      await xhighQuarantinedHandler(
        makePostReq({
          model: 'Muse-Glimmer-1.5-30B-INT4',
          messages: [{ role: 'user', content: 'ping' }],
          max_tokens: 32,
          ...(extraBody !== undefined ? { extra_body: extraBody } : {}),
        }),
        refused.res,
      );
      expect(refused.getStatus()).toBe(400);
      expect(refused.getBody()).toContain(QUARANTINE_MESSAGE);
    }
    expect(xhighQuarantineResolveCalls).toEqual([]);

    const highAllowed = createMockRes();
    await unloadedHandler(
      makePostReq({
        model: 'Muse-Glimmer-1.5-30B-INT4',
        messages: [{ role: 'user', content: 'ping' }],
        max_tokens: 32,
        extra_body: { reasoning_effort: 'high' },
      }),
      highAllowed.res,
    );
    expect(highAllowed.getStatus()).toBe(404); // Passed quarantine preflight, called resolveModel, then 404 (stub).
    expect(resolveCalls).toEqual(['Muse-Glimmer-1.5-30B-INT4']);

    // Quarantining `{ thinking: { type: 'disabled' }, extra_body: { reasoning_effort: 'xhigh' } }`
    // refuses that exact request before load without falsely cross-quarantining
    // `{ thinking: { type: 'disabled' } }`, `{ thinking: { type: 'disabled' }, extra_body: { reasoning_effort: 'max' } }`,
    // or `{ extra_body: { reasoning_effort: 'xhigh' } }`.
    const disabledXhighResolveCalls: string[] = [];
    const disabledXhighQuarantinedHandler = createHandler(emptyRegistry, {
      store: null,
      listModels: () => listedModels,
      thinkingLevels: true,
      thinkingTokenBudget: AGENT_HOST_THINKING.tokenBudget,
      turnJournal: new TurnJournal({ dir: journalDir, quarantined: new Set([fp15DisabledXhigh]) }),
      resolveModel: async (name) => {
        disabledXhighResolveCalls.push(name);
      },
    });
    const disabledXhighRefused = createMockRes();
    await disabledXhighQuarantinedHandler(
      makePostReq({
        model: 'Muse-Glimmer-1.5-30B-INT4',
        messages: [{ role: 'user', content: 'ping' }],
        max_tokens: 32,
        thinking: { type: 'disabled' },
        extra_body: { reasoning_effort: 'xhigh' },
      }),
      disabledXhighRefused.res,
    );
    expect(disabledXhighRefused.getStatus()).toBe(400);
    expect(disabledXhighRefused.getBody()).toContain(QUARANTINE_MESSAGE);
    expect(disabledXhighResolveCalls).toEqual([]);

    for (const payload of [
      { thinking: { type: 'disabled' } },
      { thinking: { type: 'disabled' }, extra_body: { reasoning_effort: 'max' } },
      { extra_body: { reasoning_effort: 'xhigh' } },
    ]) {
      const allowed = createMockRes();
      await disabledXhighQuarantinedHandler(
        makePostReq({
          model: 'Muse-Glimmer-1.5-30B-INT4',
          messages: [{ role: 'user', content: 'ping' }],
          max_tokens: 32,
          ...payload,
        }),
        allowed.res,
      );
      expect(allowed.getStatus()).toBe(404);
    }
    expect(disabledXhighResolveCalls).toEqual([
      'Muse-Glimmer-1.5-30B-INT4',
      'Muse-Glimmer-1.5-30B-INT4',
      'Muse-Glimmer-1.5-30B-INT4',
    ]);

    // Muse-Glimmer 1.0 behavior stays preserved: `high` and omitted share one fingerprint; `max` and `xhigh` are distinct.
    const fp10Omitted = await captureFingerprint('Muse-Glimmer-30B');
    const fp10High = await captureFingerprint('Muse-Glimmer-30B', { reasoning_effort: 'high' });
    const fp10Max = await captureFingerprint('Muse-Glimmer-30B', { reasoning_effort: 'max' });
    const fp10Xhigh = await captureFingerprint('Muse-Glimmer-30B', { reasoning_effort: 'xhigh' });
    expect(fp10High).toBe(fp10Omitted);
    expect(fp10Max).not.toBe(fp10Omitted);
    expect(fp10Xhigh).not.toBe(fp10Omitted);
  });

  it('routes auto-discovered Muse-Glimmer 1.5 -assistant companions through autoDraftModelPath in createInferenceHost', async () => {
    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-muse15-host-'));
    tempDirs.push(modelsDir);

    const targetDir = join(modelsDir, 'Muse-Glimmer-1.5-30B-INT4');
    const draftDir = join(modelsDir, 'Muse-Glimmer-1.5-30B-INT4-assistant');
    mkdirSync(targetDir, { recursive: true });
    mkdirSync(draftDir, { recursive: true });
    writeFileSync(join(targetDir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
    writeFileSync(join(targetDir, 'model.safetensors'), 'weights');
    writeFileSync(join(draftDir, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
    writeFileSync(join(draftDir, 'model.safetensors'), 'draft-weights');

    const calls: Array<{ path: string; options?: LoadModelOptions }> = [];
    const host = await createInferenceHost({
      modelsDir,
      port: 0,
      disableStore: true,
      sweepOrphanTempRoots: false,
      setResidencyKeepAlive: () => {},
      sweepCacheLeftovers: () => 0,
      coldCacheDrain: () => true,
      estimateContextWindow: async () => null,
      loadModel: async (path, options) => {
        calls.push({ path, options });
        return createSyncRecordingModel([]) as never;
      },
    });
    try {
      await host.loadModel('Muse-Glimmer-1.5-30B-INT4');
    } finally {
      await host.close();
    }

    expect(calls).toHaveLength(1);
    expect(calls[0]!.path).toBe(targetDir);
    expect(calls[0]!.options).toEqual(
      supportsAutomaticDFlash2('muse_glimmer') ? { autoDraftModelPath: draftDir } : { autoLoadDraft: false },
    );
    expect(calls[0]!.options?.draftModelPath).toBeUndefined();
  });
});
