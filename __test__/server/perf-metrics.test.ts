import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer as httpCreateServer, type Server } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { ChatConfig, ChatMessage, ChatResult } from '@mlx-node/core';
import type { SessionCapableModel } from '@mlx-node/lm/chat-session';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import { createHandler } from '../../packages/server/src/handler.js';
import type { IdleSweeper } from '../../packages/server/src/idle-sweeper.js';
import { MetricsTrace } from '../../packages/server/src/metrics-trace.js';
import { PERF_METRICS_MAX_SESSION_IDS, PerfMetricsRegistry } from '../../packages/server/src/perf-metrics-registry.js';
import { ModelRegistry } from '../../packages/server/src/registry.js';
import {
  PERF_METRICS_HEADER,
  stampClient,
  TurnTraceModel,
  type TracedChatConfig,
} from '../../packages/server/src/turn-trace.js';

const FIXED_NOW = Date.UTC(2026, 6, 1, 12, 0, 0);

function makeResult(overrides: Partial<ChatResult> = {}): ChatResult {
  return {
    text: 'hello',
    toolCalls: [],
    thinking: undefined,
    thinkingEnabled: false,
    numTokens: 5,
    promptTokens: 80,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: 'hello',
    cachedTokens: 20,
    performance: {
      ttftMs: 50,
      prefillTokensPerSecond: 1200,
      decodeTokensPerSecond: 60,
      itlMs: {
        samples: 4,
        mean: 16.5,
        p50: 15.0,
        p95: 22.0,
        p99: 24.0,
        max: 25.0,
        stallsOver500Ms: 0,
      },
      profilePhases: [{ name: 'forward', totalMs: 42.5, avgUsPerToken: 8500, count: 5 }],
    },
    ...overrides,
  };
}

function makeModel(seenConfigs: Array<ChatConfig | null | undefined>): SessionCapableModel {
  const start = vi.fn(async (_messages: ChatMessage[], config?: ChatConfig | null) => {
    seenConfigs.push(config);
    return makeResult();
  });
  return {
    chatSessionStart: start,
    chatSessionContinue: start,
    chatSessionContinueTool: start,
    async *chatStreamSessionStart() {
      yield {
        text: '',
        done: true,
        finishReason: 'stop',
        numTokens: 0,
        promptTokens: 0,
        reasoningTokens: 0,
        toolCalls: [],
        thinking: null,
        thinkingEnabled: false,
        rawText: '',
      };
    },
    async *chatStreamSessionContinue() {
      yield {
        text: '',
        done: true,
        finishReason: 'stop',
        numTokens: 0,
        promptTokens: 0,
        reasoningTokens: 0,
        toolCalls: [],
        thinking: null,
        thinkingEnabled: false,
        rawText: '',
      };
    },
    async *chatStreamSessionContinueTool() {
      yield {
        text: '',
        done: true,
        finishReason: 'stop',
        numTokens: 0,
        promptTokens: 0,
        reasoningTokens: 0,
        toolCalls: [],
        thinking: null,
        thinkingEnabled: false,
        rawText: '',
      };
    },
    resetCaches: vi.fn(),
  };
}

async function startTestServer(
  handler: ReturnType<typeof createHandler>,
): Promise<{ server: Server; baseUrl: string }> {
  const server = httpCreateServer((req, res) => {
    void handler(req, res);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  const port = typeof addr === 'object' && addr !== null ? addr.port : 0;
  return { server, baseUrl: `http://127.0.0.1:${port}` };
}

async function stopTestServer(server: Server): Promise<void> {
  await new Promise<void>((resolve) => server.close(() => resolve()));
}

describe('PerfMetricsRegistry', () => {
  it('validates session ids, deduplicates, toggles on/off, and reports active entries', () => {
    let now = FIXED_NOW;
    const reg = new PerfMetricsRegistry({ now: () => now });

    const on = reg.setEnabled(
      ['sess-1111', 'sess-1111', 'short', '../../etc/passwd', 'sess with space', 'sess-2222'],
      true,
    );
    expect(on).toEqual({
      enabled: true,
      count: 2,
      accepted: ['sess-1111', 'sess-2222'],
    });
    expect(reg.isEnabled('sess-1111')).toBe(true);
    expect(reg.isEnabled('sess-2222')).toBe(true);
    expect(reg.isEnabled('short')).toBe(false);
    expect(reg.isEnabled(undefined)).toBe(false);
    expect(reg.activeCount()).toBe(2);
    expect(reg.list()).toEqual(['sess-1111', 'sess-2222']);

    const off = reg.setEnabled(['sess-1111', 'invalid!'], false);
    expect(off).toEqual({ enabled: false, count: 1, accepted: ['sess-1111'] });
    expect(reg.isEnabled('sess-1111')).toBe(false);
    expect(reg.isEnabled('sess-2222')).toBe(true);
    expect(reg.activeCount()).toBe(1);
  });

  it('prunes entries once TTL expires', () => {
    let now = FIXED_NOW;
    const reg = new PerfMetricsRegistry({ ttlMs: 1_000, now: () => now });
    reg.setEnabled(['sess-aaaa'], true);
    expect(reg.isEnabled('sess-aaaa')).toBe(true);

    now += 999;
    expect(reg.isEnabled('sess-aaaa')).toBe(true);
    expect(reg.activeCount()).toBe(1);

    now += 1;
    expect(reg.isEnabled('sess-aaaa')).toBe(false);
    expect(reg.activeCount()).toBe(0);
    expect(reg.list()).toEqual([]);
  });

  it('evicts oldest entries FIFO when exceeding maxEntries and refreshes on re-enable', () => {
    let now = FIXED_NOW;
    const reg = new PerfMetricsRegistry({ maxEntries: 3, now: () => now });
    reg.setEnabled(['sess-0001', 'sess-0002', 'sess-0003'], true);
    // Refresh sess-0001 so sess-0002 becomes oldest.
    reg.setEnabled(['sess-0001'], true);
    reg.setEnabled(['sess-0004'], true);

    expect(reg.activeCount()).toBe(3);
    expect(reg.isEnabled('sess-0002')).toBe(false);
    expect(reg.list()).toEqual(['sess-0003', 'sess-0001', 'sess-0004']);
  });
});

describe('POST /v1/debug/perf-metrics', () => {
  let server: Server | null = null;
  let dir: string;
  const savedEnv = process.env.MLX_AGENT_METRICS;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-perf-metrics-'));
    delete process.env.MLX_AGENT_METRICS;
  });

  afterEach(async () => {
    if (server !== null) {
      await stopTestServer(server);
      server = null;
    }
    rmSync(dir, { recursive: true, force: true });
    if (savedEnv === undefined) delete process.env.MLX_AGENT_METRICS;
    else process.env.MLX_AGENT_METRICS = savedEnv;
  });

  it('enforces auth, rejects invalid methods and payloads, does not touch idleSweeper, and toggles TurnTraceModel', async () => {
    const registry = new ModelRegistry();
    const beginRequest = vi.fn();
    const endRequest = vi.fn();
    const idleSweeper = {
      beginRequest,
      endRequest,
      inFlight: 0,
      isPending: false,
      close: vi.fn(),
      suspendDrains: () => () => {},
      withSuspendedDrains: <T>(fn: () => T) => fn(),
    } as unknown as IdleSweeper;

    const handler = createHandler(registry, {
      authToken: 'secret-token',
      idleSweeper,
    });
    const started = await startTestServer(handler);
    server = started.server;

    // 1. Unauthenticated request -> 401
    const unauth = await fetch(`${started.baseUrl}/v1/debug/perf-metrics`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ sessionIds: ['sess-1111'], enabled: true }),
    });
    expect(unauth.status).toBe(401);

    // 2. Wrong method -> 405
    const wrongMethod = await fetch(`${started.baseUrl}/v1/debug/perf-metrics`, {
      method: 'GET',
      headers: { 'x-api-key': 'secret-token' },
    });
    expect(wrongMethod.status).toBe(405);

    // 3. Invalid payloads -> 400
    for (const badBody of [
      '{not json',
      '[]',
      JSON.stringify({ sessionIds: ['sess-1111'] }),
      JSON.stringify({ enabled: true }),
      JSON.stringify({ sessionIds: [123], enabled: true }),
      JSON.stringify({
        sessionIds: Array.from(
          { length: PERF_METRICS_MAX_SESSION_IDS + 1 },
          (_, i) => `sess-${String(i).padStart(4, '0')}`,
        ),
        enabled: true,
      }),
    ]) {
      const bad = await fetch(`${started.baseUrl}/v1/debug/perf-metrics`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: 'Bearer secret-token' },
        body: badBody,
      });
      expect(bad.status).toBe(400);
    }

    // 4. Valid toggle ON -> 200 and does NOT touch idleSweeper
    const okOn = await fetch(`${started.baseUrl}/v1/debug/perf-metrics`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': 'secret-token' },
      body: JSON.stringify({ sessionIds: ['sess-1111', 'bad'], enabled: true }),
    });
    expect(okOn.status).toBe(200);
    expect(await okOn.json()).toEqual({ ok: true, enabled: true, accepted: ['sess-1111'] });
    expect(beginRequest).not.toHaveBeenCalled();
    expect(endRequest).not.toHaveBeenCalled();
    expect(registry.perfMetrics.isEnabled('sess-1111')).toBe(true);

    // 5. Integration with TurnTraceModel sharing registry.perfMetrics
    const seenConfigs: Array<ChatConfig | null | undefined> = [];
    const inner = makeModel(seenConfigs);
    const trace = new MetricsTrace({ dir, now: () => FIXED_NOW });
    const traced = new TurnTraceModel(inner, {
      modelName: 'test-model',
      trace,
      now: () => FIXED_NOW,
      perfMetrics: registry.perfMetrics,
      coldStats: () => undefined,
      sidecarStats: () => undefined,
      watermarks: { cold: {}, sidecar: {} },
    });

    const callerCfg: TracedChatConfig = { clientSession: 'sess-1111', clientCall: 'turn', clientTurn: 1 };
    await traced.chatSessionStart([{ role: 'user', content: 'hi' }], callerCfg);
    // Must not mutate caller's config object.
    expect(callerCfg.perfMetrics).toBeUndefined();
    expect(seenConfigs[0]?.perfMetrics).toBe(true);

    // Toggle OFF via HTTP
    const okOff = await fetch(`${started.baseUrl}/v1/debug/perf-metrics`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer secret-token' },
      body: JSON.stringify({ sessionIds: ['sess-1111'], enabled: false }),
    });
    expect(okOff.status).toBe(200);
    expect(await okOff.json()).toEqual({ ok: true, enabled: false, accepted: ['sess-1111'] });

    await traced.chatSessionStart([{ role: 'user', content: 'hi again' }], callerCfg);
    expect(seenConfigs[1]?.perfMetrics).toBeUndefined();

    // Direct header `x-mlx-perf-metrics: 1` enables perfMetrics even without clientSession
    const headerCfg: TracedChatConfig = {};
    stampClient(headerCfg, { [PERF_METRICS_HEADER]: '1' });
    expect(headerCfg.perfMetrics).toBe(true);
    await traced.chatSessionStart([{ role: 'user', content: 'header turn' }], headerCfg);
    expect(seenConfigs[2]?.perfMetrics).toBe(true);

    const lines = readFileSync(trace.currentFile(), 'utf8')
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(lines).toHaveLength(3);
    expect(lines[0]).toMatchObject({
      perfMetrics: true,
      itlMs: { samples: 4, mean: 16.5, p50: 15, p95: 22, p99: 24, max: 25, stallsOver500Ms: 0 },
      profilePhases: [{ name: 'forward', totalMs: 42.5, avgUsPerToken: 8500, count: 5 }],
    });
    expect('perfMetrics' in lines[1]!).toBe(false);
    expect('profilePhases' in lines[1]!).toBe(false);
    expect(lines[1]!.itlMs).toEqual({
      samples: 4,
      mean: 16.5,
      p50: 15,
      p95: 22,
      p99: 24,
      max: 25,
      stallsOver500Ms: 0,
    });
    expect(lines[2]!.perfMetrics).toBe(true);
    expect(lines[2]!.profilePhases).toEqual([{ name: 'forward', totalMs: 42.5, avgUsPerToken: 8500, count: 5 }]);
  });
});
