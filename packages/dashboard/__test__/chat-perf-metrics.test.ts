/**
 * Per-session `/perf-metrics` backend integration: `PATCH /api/chat/conversations/:id { perfMetrics }`,
 * `ComposerStore` persistence, `AgentHost.prepare()` resync after restart, Work subagent inheritance on
 * `subagent_spawned`, active-child bulk disable, and graceful degradation when the engine is older or absent.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { patchConversationInput } from '../src/chat/route-input.js';
import type { ConversationEvent } from '../src/chat/types.js';
import { fakeService, until, type Json } from './helpers/chat-fake.js';
import { DEFAULT_ENGINE_SCRIPT, gate, PERF_METRICS_PATH, SELECT_PATH, type FakeEngine } from './helpers/fake-engine.js';

function perfPosts(engine: FakeEngine): Array<{ sessionIds: string[]; enabled: boolean }> {
  return engine.requests
    .filter((r) => r.method === 'POST' && r.path === PERF_METRICS_PATH)
    .map((r) => JSON.parse(r.body) as { sessionIds: string[]; enabled: boolean });
}

describe('patchConversationInput { perfMetrics }', () => {
  it('accepts boolean perfMetrics and rejects wrong types or extra fields', () => {
    expect(patchConversationInput({ perfMetrics: true })).toEqual({ perfMetrics: true });
    expect(patchConversationInput({ perfMetrics: false })).toEqual({ perfMetrics: false });
    expect(() => patchConversationInput({ perfMetrics: 'on' })).toThrow();
    expect(() => patchConversationInput({ perfMetrics: true, title: 'x' })).toThrow();
  });
});

describe('ChatService perfMetrics toggle and engine sync', () => {
  it('defaults off on new conversations, persists in ComposerStore, syncs immediately, and resyncs in prepare() after restart', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario: Json) => {
        scenario.prompts = [
          {
            match: '',
            steps: [
              { text: 'ok', chunk: 2 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    let restarted: ReturnType<typeof fake.restart> | null = null;
    try {
      const engine = await fake.engine();
      const created = await fake.service.create({ mode: 'chat', text: 'hello' });
      const id = created.conversation.id;
      expect(created.conversation.perfMetrics).toBe(false);

      const events: ConversationEvent[] = [];
      const detach = fake.service.watchConversation(id, (e) => events.push(e));
      await until(() =>
        events.some((e) => (e.type === 'sync' && e.turn === null) || (e.type === 'turn' && e.turn === null)),
      );
      expect(perfPosts(engine)).toEqual([]);

      const initialSync = events.find((e) => e.type === 'sync')!;
      expect(initialSync.type === 'sync' && initialSync.conversation.perfMetrics).toBe(false);

      // Enable perf metrics: persisted, broadcasted, and synced immediately to local engine.
      const enabled = await fake.service.patch(id, { perfMetrics: true });
      expect(enabled.perfMetrics).toBe(true);
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id], enabled: true }]);
      expect(JSON.parse(readFileSync(join(fake.paths.composer, `${id}.json`), 'utf8'))).toEqual({
        queue: [],
        perfMetrics: true,
      });
      expect(events.some((e) => e.type === 'conversation' && e.conversation.perfMetrics === true)).toBe(true);
      detach();

      // Restart ChatService (simulating app or server restart): persisted flag reloads and prepare() resyncs on next turn.
      await fake.service.close();
      restarted = fake.restart();
      engine.requests.length = 0;
      const reEvents: ConversationEvent[] = [];
      const reDetach = restarted.watchConversation(id, (e) => reEvents.push(e));
      await until(() => reEvents.some((e) => e.type === 'sync'));
      const reloadedSync = reEvents.find((e) => e.type === 'sync')!;
      expect(reloadedSync.type === 'sync' && reloadedSync.conversation.perfMetrics).toBe(true);

      await restarted.prompt(id, 'next turn');
      await until(() => reEvents.some((e) => e.type === 'turn' && e.turn === null));
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id], enabled: true }]);

      // Disable perf metrics: syncs false and clears persisted flag.
      engine.requests.length = 0;
      const disabled = await restarted.patch(id, { perfMetrics: false });
      expect(disabled.perfMetrics).toBe(false);
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id], enabled: false }]);
      reDetach();
    } finally {
      if (restarted !== null) await restarted.close();
      await fake.close();
    }
  });

  it('never fails or blocks turns when engine returns 404 or is unreachable', async () => {
    const fake = fakeService('chat-basic', {
      engine: (req) => {
        if (req.path === PERF_METRICS_PATH) return { status: 404, json: { error: 'not found' } };
        return { json: { input_tokens: 1 } };
      },
      mutate: (scenario: Json) => {
        scenario.prompts = [
          {
            match: '',
            steps: [
              { text: 'still works', chunk: 11 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    try {
      const created = await fake.service.create({ mode: 'chat', text: 'first' });
      const id = created.conversation.id;
      const events: ConversationEvent[] = [];
      const detach = fake.service.watchConversation(id, (e) => events.push(e));
      await until(() =>
        events.some((e) => (e.type === 'sync' && e.turn === null) || (e.type === 'turn' && e.turn === null)),
      );

      // 404 on PATCH succeeds cleanly.
      const updated = await fake.service.patch(id, { perfMetrics: true });
      expect(updated.perfMetrics).toBe(true);

      // Next turn runs normally even when prepare() gets 404 from /v1/debug/perf-metrics.
      const prevEnds = events.filter((e) => e.type === 'turn' && e.turn === null).length;
      await fake.service.prompt(id, 'second');
      await until(
        () => events.filter((e) => e.type === 'turn' && e.turn === null && e.outcome === 'completed').length > prevEnds,
      );

      // Missing endpoint on PATCH also succeeds cleanly without throwing.
      fake.endpoint.current = null;
      const off = await fake.service.patch(id, { perfMetrics: false });
      expect(off.perfMetrics).toBe(false);
      detach();
    } finally {
      await fake.close();
    }
  });

  it('Work subagents inherit perfMetrics on subagent_spawned and are included when toggling off', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-perf-work-'));
    const project = join(root, 'proj');
    const helperEnd = join(root, 'helper.end');
    mkdirSync(project, { recursive: true });
    const fake = fakeService('work-edit', {
      mutate: (scenario: Json) => {
        scenario.prompts = [
          {
            match: 'spawn',
            steps: [
              { helper: { child: 'child-perf-1', endOn: helperEnd, wake: false } },
              { text: 'spawned', chunk: 7 },
              { turnCompleted: { inputTokens: 20, outputTokens: 5 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
          {
            match: '',
            steps: [
              { text: 'ready', chunk: 5 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    try {
      const engine = await fake.engine();
      const created = await fake.service.create({ mode: 'work', cwd: project, text: 'hello' });
      const id = created.conversation.id;
      const events: ConversationEvent[] = [];
      const detach = fake.service.watchConversation(id, (e) => events.push(e));
      await until(() =>
        events.some((e) => (e.type === 'sync' && e.turn === null) || (e.type === 'turn' && e.turn === null)),
      );

      await fake.service.patch(id, { perfMetrics: true });
      engine.requests.length = 0;

      // Spawn a background subagent while perfMetrics is enabled on the parent.
      await fake.service.prompt(id, 'spawn');
      await until(() => perfPosts(engine).some((p) => p.enabled === true && p.sessionIds.includes('child-perf-1')));
      expect(perfPosts(engine)).toContainEqual({ sessionIds: [id], enabled: true });
      expect(perfPosts(engine)).toContainEqual({ sessionIds: ['child-perf-1'], enabled: true });

      // Turning perfMetrics off while the subagent is still active syncs BOTH parent and active child!
      engine.requests.length = 0;
      const off = await fake.service.patch(id, { perfMetrics: false });
      expect(off.perfMetrics).toBe(false);
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id, 'child-perf-1'], enabled: false }]);

      // Let the helper exit cleanly before cleanup.
      writeFileSync(helperEnd, 'done\n');
      detach();
    } finally {
      await fake.close();
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('does not re-enable perfMetrics when Off succeeds while a turn is paused in prepare()', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario: Json) => {
        scenario.prompts = [
          {
            match: '',
            steps: [
              { text: 'ok', chunk: 2 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    try {
      const engine = await fake.engine();
      const created = await fake.service.create({ mode: 'chat', text: 'first' });
      const id = created.conversation.id;
      const events: ConversationEvent[] = [];
      const detach = fake.service.watchConversation(id, (e) => events.push(e));
      await until(() =>
        events.some((e) => (e.type === 'sync' && e.turn === null) || (e.type === 'turn' && e.turn === null)),
      );

      // Enable perfMetrics before starting the second turn.
      await fake.service.patch(id, { perfMetrics: true });
      engine.requests.length = 0;

      // Hold selectModel in prepare() with a deferred gate and track effective engine state per session.
      const selectGate = gate();
      let selectPaused = false;
      const engineState = new Map<string, boolean>([[id, true]]);
      engine.script((req) => {
        if (req.method === 'POST' && req.path === SELECT_PATH) {
          selectPaused = true;
          return { until: selectGate.promise, json: { input_tokens: 1 } };
        }
        if (req.method === 'POST' && req.path === PERF_METRICS_PATH) {
          const body = JSON.parse(req.body) as { sessionIds: string[]; enabled: boolean };
          for (const sid of body.sessionIds) engineState.set(sid, body.enabled);
          return DEFAULT_ENGINE_SCRIPT(req);
        }
        return DEFAULT_ENGINE_SCRIPT(req);
      });

      const prevEnds = events.filter((e) => e.type === 'turn' && e.turn === null).length;
      await fake.service.prompt(id, 'second turn while enabled');
      await until(() => selectPaused);

      // Turn perfMetrics OFF while prepare() is paused.
      const off = await fake.service.patch(id, { perfMetrics: false });
      expect(off.perfMetrics).toBe(false);
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id], enabled: false }]);
      expect(engineState.get(id)).toBe(false);

      // Resume prepare() and let the turn complete.
      selectGate.open();
      await until(
        () => events.filter((e) => e.type === 'turn' && e.turn === null && e.outcome === 'completed').length > prevEnds,
      );

      // Engine must NOT receive a stale enabled: true after enabled: false.
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id], enabled: false }]);
      expect(engineState.get(id)).toBe(false);
      detach();
    } finally {
      await fake.close();
    }
  });

  it('serializes PATCH Off after an already in-flight prepare() perfMetrics resync so final state is off', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario: Json) => {
        scenario.prompts = [
          {
            match: '',
            steps: [
              { text: 'ok', chunk: 2 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    try {
      const engine = await fake.engine();
      const created = await fake.service.create({ mode: 'chat', text: 'first' });
      const id = created.conversation.id;
      const events: ConversationEvent[] = [];
      const detach = fake.service.watchConversation(id, (e) => events.push(e));
      await until(() =>
        events.some((e) => (e.type === 'sync' && e.turn === null) || (e.type === 'turn' && e.turn === null)),
      );

      await fake.service.patch(id, { perfMetrics: true });
      engine.requests.length = 0;

      const resyncGate = gate();
      let resyncInFlight = false;
      const appliedOrder: boolean[] = [];
      engine.script((req) => {
        if (req.method === 'POST' && req.path === PERF_METRICS_PATH) {
          const body = JSON.parse(req.body) as { sessionIds: string[]; enabled: boolean };
          if (body.enabled === true && !resyncInFlight) {
            resyncInFlight = true;
            return {
              until: resyncGate.promise.then(() => {
                appliedOrder.push(true);
              }),
              json: { ok: true, enabled: true, accepted: body.sessionIds },
            };
          }
          appliedOrder.push(body.enabled);
          return DEFAULT_ENGINE_SCRIPT(req);
        }
        return DEFAULT_ENGINE_SCRIPT(req);
      });

      const prevEnds = events.filter((e) => e.type === 'turn' && e.turn === null).length;
      await fake.service.prompt(id, 'second turn');
      await until(() => resyncInFlight);

      // Start PATCH Off while prepare()'s enabled: true POST is in flight on the wire.
      const patchPromise = fake.service.patch(id, { perfMetrics: false });
      // Wait until PATCH has persisted and updated conversation state (syncPerfMetrics is now queued behind resync).
      await until(() => events.some((e) => e.type === 'conversation' && e.conversation.perfMetrics === false));
      // Because syncs for the same session are serialized, Off has NOT dispatched concurrently on the wire yet.
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id], enabled: true }]);
      // Release the in-flight resync so the serialized Off toggle runs strictly after it.
      resyncGate.open();
      const off = await patchPromise;
      expect(off.perfMetrics).toBe(false);

      await until(
        () => events.filter((e) => e.type === 'turn' && e.turn === null && e.outcome === 'completed').length > prevEnds,
      );

      expect(perfPosts(engine)).toEqual([
        { sessionIds: [id], enabled: true },
        { sessionIds: [id], enabled: false },
      ]);
      expect(appliedOrder).toEqual([true, false]);
      detach();
    } finally {
      await fake.close();
    }
  });

  it('retries a failed perfMetrics Off sync in prepare() on the next turn and stops once acknowledged', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario: Json) => {
        scenario.prompts = [
          {
            match: '',
            steps: [
              { text: 'ok', chunk: 2 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    try {
      const engine = await fake.engine();
      const created = await fake.service.create({ mode: 'chat', text: 'first' });
      const id = created.conversation.id;
      const events: ConversationEvent[] = [];
      const detach = fake.service.watchConversation(id, (e) => events.push(e));
      await until(() =>
        events.some((e) => (e.type === 'sync' && e.turn === null) || (e.type === 'turn' && e.turn === null)),
      );

      let failPerfMetrics = false;
      const engineState = new Map<string, boolean>();
      engine.script((req) => {
        if (req.method === 'POST' && req.path === PERF_METRICS_PATH) {
          if (failPerfMetrics) return { status: 500, json: { error: 'transient failure' } };
          const body = JSON.parse(req.body) as { sessionIds: string[]; enabled: boolean };
          for (const sid of body.sessionIds) engineState.set(sid, body.enabled);
          return DEFAULT_ENGINE_SCRIPT(req);
        }
        return DEFAULT_ENGINE_SCRIPT(req);
      });

      // Enable perfMetrics: engine confirms true.
      const on = await fake.service.patch(id, { perfMetrics: true });
      expect(on.perfMetrics).toBe(true);
      expect(engineState.get(id)).toBe(true);

      // Inject transient 500 during PATCH { perfMetrics: false }: engine still has true.
      failPerfMetrics = true;
      engine.requests.length = 0;
      const off = await fake.service.patch(id, { perfMetrics: false });
      expect(off.perfMetrics).toBe(false);
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id], enabled: false }]);
      expect(engineState.get(id)).toBe(true);

      // Clear transient failure and run the next turn: prepare() retries enabled: false before dispatch.
      failPerfMetrics = false;
      engine.requests.length = 0;
      const prevEnds1 = events.filter((e) => e.type === 'turn' && e.turn === null).length;
      await fake.service.prompt(id, 'turn after failed off');
      await until(
        () =>
          events.filter((e) => e.type === 'turn' && e.turn === null && e.outcome === 'completed').length > prevEnds1,
      );
      expect(perfPosts(engine)).toEqual([{ sessionIds: [id], enabled: false }]);
      expect(engineState.get(id)).toBe(false);

      // A subsequent turn does NOT redundantly post enabled: false again once acknowledged.
      engine.requests.length = 0;
      const prevEnds2 = events.filter((e) => e.type === 'turn' && e.turn === null).length;
      await fake.service.prompt(id, 'turn after acknowledged off');
      await until(
        () =>
          events.filter((e) => e.type === 'turn' && e.turn === null && e.outcome === 'completed').length > prevEnds2,
      );
      expect(perfPosts(engine)).toEqual([]);
      expect(engineState.get(id)).toBe(false);
      detach();
    } finally {
      await fake.close();
    }
  });

  it('clears a pending failed Off when perfMetrics is toggled back ON so Off never overrides On', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario: Json) => {
        scenario.prompts = [
          {
            match: '',
            steps: [
              { text: 'ok', chunk: 2 },
              { turnCompleted: { inputTokens: 10, outputTokens: 2 } },
              { end: { stopReason: 'end_turn' } },
            ],
          },
        ];
      },
    });
    try {
      const engine = await fake.engine();
      const created = await fake.service.create({ mode: 'chat', text: 'first' });
      const id = created.conversation.id;
      const events: ConversationEvent[] = [];
      const detach = fake.service.watchConversation(id, (e) => events.push(e));
      await until(() =>
        events.some((e) => (e.type === 'sync' && e.turn === null) || (e.type === 'turn' && e.turn === null)),
      );

      let failPerfMetrics = false;
      let pauseSelect = false;
      const selectGate = gate();
      let selectPaused = false;
      const engineState = new Map<string, boolean>();
      engine.script((req) => {
        if (req.method === 'POST' && req.path === SELECT_PATH && pauseSelect) {
          selectPaused = true;
          return { until: selectGate.promise, json: { input_tokens: 1 } };
        }
        if (req.method === 'POST' && req.path === PERF_METRICS_PATH) {
          if (failPerfMetrics) return { status: 500, json: { error: 'transient failure' } };
          const body = JSON.parse(req.body) as { sessionIds: string[]; enabled: boolean };
          for (const sid of body.sessionIds) engineState.set(sid, body.enabled);
          return DEFAULT_ENGINE_SCRIPT(req);
        }
        return DEFAULT_ENGINE_SCRIPT(req);
      });

      await fake.service.patch(id, { perfMetrics: true });
      expect(engineState.get(id)).toBe(true);

      // Fail PATCH Off so pendingPerfMetricsOff holds id.
      failPerfMetrics = true;
      await fake.service.patch(id, { perfMetrics: false });
      expect(engineState.get(id)).toBe(true);

      // Recover engine, pause a turn inside prepare(), and toggle perfMetrics back ON while Off is pending.
      failPerfMetrics = false;
      pauseSelect = true;
      engine.requests.length = 0;
      const prevEnds = events.filter((e) => e.type === 'turn' && e.turn === null).length;
      await fake.service.prompt(id, 'turn while off pending');
      await until(() => selectPaused);

      const reEnabled = await fake.service.patch(id, { perfMetrics: true });
      expect(reEnabled.perfMetrics).toBe(true);
      expect(engineState.get(id)).toBe(true);

      // Release prepare() and let the turn complete: pending Off must be cleared and never override On.
      selectGate.open();
      await until(
        () => events.filter((e) => e.type === 'turn' && e.turn === null && e.outcome === 'completed').length > prevEnds,
      );

      const posts = perfPosts(engine);
      expect(posts.length).toBeGreaterThanOrEqual(1);
      expect(posts.every((p) => p.enabled === true)).toBe(true);
      expect(engineState.get(id)).toBe(true);
      detach();
    } finally {
      await fake.close();
    }
  });
});
