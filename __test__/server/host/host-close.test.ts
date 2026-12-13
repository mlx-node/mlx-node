import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { LoadableModel } from '@mlx-node/lm';
import type { ServableModel } from '@mlx-node/server';
import { FLUSH_MS } from '@mlx-node/server/supervision';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { createInferenceHost, type InferenceHost } from '../../../packages/server/src/host/index.js';

/**
 * Splash `flushRestorePoints` under `supervision::kFlush`: a clean stop
 * closes the HTTP server first, then every loaded model's SSD cache in turn
 * against ONE deadline, then drains the other families' process tier with
 * whatever is left. A crashed host's temporary caches go at the next start.
 */

let scratch: string[] = [];
let hosts: InferenceHost[] = [];

afterEach(async () => {
  for (const host of hosts) await host.close({ timeoutMs: 250 }).catch(() => undefined);
  hosts = [];
  for (const dir of scratch) await rm(dir, { recursive: true, force: true }).catch(() => undefined);
  scratch = [];
});

async function modelsDir(): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), 'mlx-host-close-'));
  scratch.push(root);
  await mkdir(join(root, 'qwen'), { recursive: true });
  await writeFile(join(root, 'qwen', 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }), 'utf-8');
  return root;
}

describe('host close', () => {
  async function decisionHost() {
    const host = await createInferenceHost({
      port: 0,
      modelsDir: await modelsDir(),
      disableStore: true,
      estimateContextWindow: async () => null,
      coldCacheDrain: () => true,
      sweepCacheLeftovers: () => 0,
    });
    hosts.push(host);
    let disposed = 0;
    const model = {
      kind: 'decision' as const,
      async decideRaw(): Promise<never> {
        throw new Error('not invoked');
      },
      async dispose() {
        await new Promise<void>((resolve) => setImmediate(resolve));
        disposed++;
      },
    };
    host.server.registry.registerDecision('clef-2', model);
    host.server.registry.registerDecision('alias', model);
    return { host, disposals: () => disposed };
  }

  it('awaits the final decision model disposal once across aliases', async () => {
    const { host, disposals } = await decisionHost();
    await host.close({ timeoutMs: 250 });
    expect(disposals()).toBe(1);
    expect(host.server.registry.decisions.list()).toHaveLength(0);
  });

  it('lets a late decision release its model after a forced close', async () => {
    const { host, disposals } = await decisionHost();
    const started = Promise.withResolvers<void>();
    const finish = Promise.withResolvers<void>();
    const lease = host.server.registry.decisions.acquire('alias')!;
    const request = host.server.modelWork.withInference(() =>
      lease.run(async () => {
        started.resolve();
        await finish.promise;
      }),
    );
    await started.promise;
    try {
      await host.close({ timeoutMs: 0 });
      expect(disposals()).toBe(0);
      expect(host.server.registry.decisions.list()).toHaveLength(0);
    } finally {
      finish.resolve();
      await request;
      lease.release();
    }
    await host.server.registry.settleModelDisposals();
    expect(disposals()).toBe(1);
  });

  it('disposes a decision model when primary is unregistered with dispose and the last alias drops later without dispose', async () => {
    const { host, disposals } = await decisionHost();
    host.server.registry.unregister('clef-2', { dispose: true });
    expect(disposals()).toBe(0);
    // Dropping the final alias without `{ dispose: true }` (e.g. during alias repointing) still triggers disposal.
    host.server.registry.unregister('alias');
    await host.server.registry.settleModelDisposals();
    expect(disposals()).toBe(1);
  });

  it('catches synchronous throws from decision model dispose() without escaping unregister()', async () => {
    const host = await createInferenceHost({
      port: 0,
      modelsDir: await modelsDir(),
      disableStore: true,
      estimateContextWindow: async () => null,
      coldCacheDrain: () => true,
      sweepCacheLeftovers: () => 0,
    });
    hosts.push(host);
    const released = vi.fn();
    host.server.registry.setBindingReleaseListener(released);
    const throwingModel = {
      kind: 'decision' as const,
      async decideRaw(): Promise<never> {
        throw new Error('not invoked');
      },
      dispose(): Promise<void> {
        throw new Error('sync dispose boom');
      },
    };
    host.server.registry.registerDecision('clef-boom', throwingModel);
    expect(() => host.server.registry.unregister('clef-boom', { dispose: true })).not.toThrow();
    await expect(host.server.registry.settleModelDisposals()).resolves.toBeUndefined();
    expect(released).toHaveBeenCalledTimes(1);
  });

  it('cancels queued decision disposal when the same instance is synchronously re-registered before microtask runs', async () => {
    const host = await createInferenceHost({
      port: 0,
      modelsDir: await modelsDir(),
      disableStore: true,
      estimateContextWindow: async () => null,
      coldCacheDrain: () => true,
      sweepCacheLeftovers: () => 0,
    });
    hosts.push(host);
    const released = vi.fn();
    host.server.registry.setBindingReleaseListener(released);
    let disposed = 0;
    const decideRaw = vi.fn(async () => ({
      answers: { flag: { type: 'noul' as const, noul: 0.9 } },
      usage: { input_tokens: 10, output_tokens: 0 as const },
    }));
    const model = {
      kind: 'decision' as const,
      decideRaw,
      async dispose() {
        disposed++;
      },
    };

    host.server.registry.registerDecision('clef-2', model);
    // Unregister last idle alias with `{ dispose: true }`, then synchronously re-register BEFORE the microtask runs.
    host.server.registry.unregister('clef-2', { dispose: true });
    host.server.registry.registerDecision('clef-2', model);
    await host.server.registry.settleModelDisposals();

    expect(disposed).toBe(0);
    expect(released).not.toHaveBeenCalled();
    expect(host.server.registry.decisions.get('clef-2')).toBe(model);

    // Subsequent request through the revived alias succeeds.
    const lease = host.server.registry.decisions.acquire('clef-2')!;
    expect(lease).toBeDefined();
    try {
      const response = await lease.run(() => {
        if (!('decideRaw' in lease.model)) throw new Error('expected DecisionModel');
        return lease.model.decideRaw('{}');
      });
      expect(response.answers.flag).toEqual({ type: 'noul', noul: 0.9 });
    } finally {
      lease.release();
    }
    expect(decideRaw).toHaveBeenCalledTimes(1);

    // Unregistering again without re-registering runs dispose() once.
    host.server.registry.unregister('clef-2', { dispose: true });
    await host.server.registry.settleModelDisposals();
    expect(disposed).toBe(1);
    expect(released).toHaveBeenCalledTimes(1);
  });

  it('rejects re-registration once decision model disposal has started or completed', async () => {
    const host = await createInferenceHost({
      port: 0,
      modelsDir: await modelsDir(),
      disableStore: true,
      estimateContextWindow: async () => null,
      coldCacheDrain: () => true,
      sweepCacheLeftovers: () => 0,
    });
    hosts.push(host);
    const disposeStarted = Promise.withResolvers<void>();
    const finishDispose = Promise.withResolvers<void>();
    const model = {
      kind: 'decision' as const,
      async decideRaw(): Promise<never> {
        throw new Error('not invoked');
      },
      async dispose() {
        disposeStarted.resolve();
        await finishDispose.promise;
      },
    };
    const healthy = {
      kind: 'decision' as const,
      async decideRaw(): Promise<never> {
        throw new Error('not invoked');
      },
    };

    host.server.registry.registerDecision('clef-2', model);
    host.server.registry.unregister('clef-2', { dispose: true });
    await disposeStarted.promise;

    // Attempting to re-register the in-flight disposing model throws without disturbing existing bindings.
    host.server.registry.registerDecision('clef-2', healthy);
    expect(() => host.server.registry.registerDecision('clef-2', model)).toThrow(
      'Cannot register a decision model that is disposing or disposed',
    );
    expect(() => host.server.registry.registerAny('other', model)).toThrow(
      'Cannot register a decision model that is disposing or disposed',
    );
    expect(host.server.registry.decisions.get('clef-2')).toBe(healthy);

    finishDispose.resolve();
    await host.server.registry.settleModelDisposals();

    // Still rejected after disposal finishes.
    expect(() => host.server.registry.registerDecision('after-dispose', model)).toThrow(
      'Cannot register a decision model that is disposing or disposed',
    );
  });

  // Mutation HC1: a fresh FLUSH_MS deadline per model → red (the second
  // model's deadline is 6 s away, not 2 s).
  it('closes every cache in one flush budget, after the server', async () => {
    let clock = 1_000_000;
    const events: string[] = [];
    const deadlines: Array<{ model: string; left: number }> = [];
    const drains: number[] = [];
    const lines: string[] = [];
    let sweeps = 0;
    const host = await createInferenceHost({
      port: 0,
      disableStore: true,
      modelsDir: await modelsDir(),
      estimateContextWindow: async () => null,
      loadModel: async () => ({}) as unknown as LoadableModel,
      sweepCacheLeftovers: () => {
        sweeps += 1;
        return 0;
      },
      coldCacheDrain: (timeoutMs) => {
        events.push('drain');
        drains.push(timeoutMs);
        return true;
      },
      now: () => clock,
      log: (line) => lines.push(line),
    });
    hosts.push(host);
    expect(sweeps).toBe(1);

    const cacheModel = (name: string, takesMs: number): ServableModel =>
      ({
        closeCache: async (deadlineMs: number) => {
          events.push(`closeCache ${name}`);
          deadlines.push({ model: name, left: deadlineMs - clock });
          clock += takesMs;
          return true;
        },
      }) as unknown as ServableModel;
    const first = cacheModel('a', 4000);
    host.server.registry.register('a', first);
    host.server.registry.register('a-alias', first);
    host.server.registry.register('b', cacheModel('b', 500));

    const serverClose = host.server.close.bind(host.server);
    host.server.close = async (opts) => {
      events.push('server.close');
      return serverClose(opts);
    };

    await host.close({ timeoutMs: 250 });

    expect(events).toEqual(['server.close', 'closeCache a', 'closeCache b', 'drain']);
    expect(deadlines).toEqual([
      { model: 'a', left: FLUSH_MS },
      { model: 'b', left: FLUSH_MS - 4000 },
    ]);
    expect(drains).toEqual([FLUSH_MS - 4500]);
    expect(lines).toEqual(['[mlx] SSD cache close: 2 of 2 flushed']);
  });

  // Mutation HL1: the close line counts a cache that missed its deadline as
  // flushed → red.
  it('logs how many caches flushed, missed the deadline or failed', async () => {
    let clock = 1_000_000;
    const lines: string[] = [];
    const host = await createInferenceHost({
      port: 0,
      disableStore: true,
      modelsDir: await modelsDir(),
      sweepOrphanTempRoots: false,
      estimateContextWindow: async () => null,
      loadModel: async () => ({}) as unknown as LoadableModel,
      coldCacheDrain: () => true,
      now: () => clock,
      log: (line) => lines.push(line),
    });
    hosts.push(host);
    const model = (closeCache: () => Promise<boolean>): ServableModel => ({ closeCache }) as unknown as ServableModel;
    host.server.registry.register(
      'flushed',
      model(async () => {
        clock += FLUSH_MS;
        return true;
      }),
    );
    host.server.registry.register(
      'late',
      model(async () => false),
    );
    host.server.registry.register(
      'failed',
      model(async () => {
        throw new Error('tier gone');
      }),
    );
    host.server.registry.register(
      'hung',
      model(() => new Promise<boolean>(() => undefined)),
    );

    await host.close({ timeoutMs: 250 });

    expect(lines).toEqual(['[mlx] SSD cache close: 1 of 4 flushed, 2 not flushed in time, 1 failed']);
  });

  it('logs nothing when no loaded model has an SSD cache', async () => {
    const lines: string[] = [];
    const host = await createInferenceHost({
      port: 0,
      disableStore: true,
      modelsDir: await modelsDir(),
      sweepOrphanTempRoots: false,
      estimateContextWindow: async () => null,
      loadModel: async () => ({}) as unknown as LoadableModel,
      coldCacheDrain: () => true,
      log: (line) => lines.push(line),
    });
    hosts.push(host);
    host.server.registry.register('plain', {} as unknown as ServableModel);

    await host.close({ timeoutMs: 250 });

    expect(lines).toEqual([]);
  });

  it('skips the start sweep when the host is told to leave leftovers alone', async () => {
    let sweeps = 0;
    const host = await createInferenceHost({
      port: 0,
      disableStore: true,
      modelsDir: await modelsDir(),
      sweepOrphanTempRoots: false,
      estimateContextWindow: async () => null,
      loadModel: async () => ({}) as unknown as LoadableModel,
      sweepCacheLeftovers: () => {
        sweeps += 1;
        return 0;
      },
      coldCacheDrain: () => true,
    });
    hosts.push(host);
    expect(sweeps).toBe(0);
  });
});
