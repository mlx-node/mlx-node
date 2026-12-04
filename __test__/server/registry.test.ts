import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { SessionCapableModel } from '@mlx-node/lm';
import { ModelRegistry } from '@mlx-node/server';
import { describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

/**
 * Build a minimal session-capable model mock. Every method is a vi.fn() so
 * tests can spy or stub per-method when needed.
 */
function createMockSessionModel(): SessionCapableModel {
  const emptyResult = {
    text: '',
    toolCalls: [],
    thinking: null,
    numTokens: 0,
    promptTokens: 0,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: '',
    performance: undefined,
  };
  // eslint-disable-next-line @typescript-eslint/require-await
  async function* emptyStream(): AsyncGenerator<Record<string, unknown>> {
    yield { done: true, text: '', finishReason: 'stop', toolCalls: [], numTokens: 0, promptTokens: 0 };
  }
  return {
    chatSessionStart: vi.fn().mockResolvedValue(emptyResult),
    chatSessionContinue: vi.fn().mockResolvedValue(emptyResult),
    chatSessionContinueTool: vi.fn().mockResolvedValue(emptyResult),
    chatStreamSessionStart: vi.fn(() => emptyStream()),
    chatStreamSessionContinue: vi.fn(() => emptyStream()),
    chatStreamSessionContinueTool: vi.fn(() => emptyStream()),
    resetCaches: vi.fn().mockResolvedValue(undefined),
  } as unknown as SessionCapableModel;
}

describe('ModelRegistry', () => {
  it("keeps the first registration's identity across alias registrations", () => {
    const registry = new ModelRegistry();
    const model = createMockSessionModel();
    const identity = { modelId: 'Qwen3.6-27B', modelType: 'qwen3_5', contextWindow: 262144 };
    registry.register('Qwen3.6-27B', model, { identity });
    registry.register('claude-haiku-4-5', model, {
      identity: { modelId: 'claude-haiku-4-5', modelType: 'other', contextWindow: 1 },
    });
    registry.register('claude-sonnet-4-5', model);

    expect(registry.getSessionRegistry('claude-haiku-4-5')!.identity).toEqual(identity);
    const resident = registry.listResidentModels();
    expect(resident).toHaveLength(1);
    expect(resident[0]!.names).toEqual(['Qwen3.6-27B', 'claude-haiku-4-5', 'claude-sonnet-4-5']);
    expect(resident[0]!.model).toBe(model);
    expect(resident[0]!.sessions.identity).toEqual(identity);
  });

  it('registers and retrieves a model', () => {
    const registry = new ModelRegistry();
    const mockModel = createMockSessionModel();

    registry.register('test-model', mockModel);

    expect(registry.get('test-model')).toBe(mockModel);
  });

  it('returns undefined for unknown model', () => {
    const registry = new ModelRegistry();

    expect(registry.get('nonexistent')).toBeUndefined();
  });

  it('replaces a model when registering with the same name', () => {
    const registry = new ModelRegistry();
    const model1 = createMockSessionModel();
    const model2 = createMockSessionModel();

    registry.register('test-model', model1);
    registry.register('test-model', model2);

    expect(registry.get('test-model')).toBe(model2);
  });

  it('lists all registered models in OpenAI format', () => {
    const registry = new ModelRegistry();
    registry.register('model-a', createMockSessionModel());
    registry.register('model-b', createMockSessionModel());

    const models = registry.list();

    expect(models).toHaveLength(2);
    expect(models[0].id).toBe('model-a');
    expect(models[0].object).toBe('model');
    expect(models[0].owned_by).toBe('mlx-node');
    expect(typeof models[0].created).toBe('number');
    expect(models[1].id).toBe('model-b');
  });

  it('returns empty list when no models registered', () => {
    const registry = new ModelRegistry();
    expect(registry.list()).toEqual([]);
  });

  it('unregisters a model and returns true', () => {
    const registry = new ModelRegistry();
    registry.register('model-a', createMockSessionModel());

    expect(registry.unregister('model-a')).toBe(true);
    expect(registry.get('model-a')).toBeUndefined();
  });

  it('retries a transient warm-owner release during final binding teardown', async () => {
    const registry = new ModelRegistry();
    let releaseAttempts = 0;
    const releaseCacheOwner = vi.fn(async (_ownerId: string) => {
      releaseAttempts += 1;
      if (releaseAttempts === 1) throw new Error('transient release failure');
    });
    const model = Object.assign(createMockSessionModel(), { releaseCacheOwner });
    registry.register('model-a', model);
    const sessionRegistry = registry.getSessionRegistry('model-a')!;
    const { session } = sessionRegistry.getOrCreate(null, null);
    await session.send('warm owner');
    const ownerId = (model.chatSessionStart as ReturnType<typeof vi.fn>).mock.calls[0][1].cacheOwnerId;
    sessionRegistry.adopt('warm-response', session, null);

    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    try {
      expect(registry.unregister('model-a')).toBe(true);
      // No direct flush through the captured SessionRegistry: final teardown
      // must retain and retry its own otherwise-unreachable cleanup.
      await vi.waitFor(() => expect(releaseCacheOwner).toHaveBeenCalledTimes(2), { timeout: 1000 });
    } finally {
      consoleError.mockRestore();
    }

    expect(releaseCacheOwner.mock.calls.map(([releasedOwner]) => releasedOwner)).toEqual([ownerId, ownerId]);
  });

  // Mutation M14: dispose at `unregister` time, before the last lease and
  // persist release → red.
  it('disposes a released model only once its last lease and persist release', async () => {
    const registry = new ModelRegistry();
    const dispose = vi.fn(async () => undefined);
    const model = Object.assign(createMockSessionModel(), { dispose });
    registry.register('model-a', model);
    registry.register('alias', model);
    const lease = registry.acquireDispatchLease('model-a')!;
    registry.retainBinding(model);
    expect(registry.dispatchLeaseCount).toBe(1);

    registry.unregister('model-a', { dispose: true });
    registry.unregister('alias', { dispose: true });
    await registry.settleModelDisposals();
    expect(dispose).not.toHaveBeenCalled();

    registry.releaseDispatchLease(lease.model);
    expect(registry.dispatchLeaseCount).toBe(0);
    await registry.settleModelDisposals();
    expect(dispose).not.toHaveBeenCalled();

    registry.releaseBinding(model);
    await registry.settleModelDisposals();
    expect(dispose).toHaveBeenCalledTimes(1);
  });

  it('a plain unregister or a revived binding never disposes', async () => {
    const registry = new ModelRegistry();
    const dispose = vi.fn(async () => undefined);
    const model = Object.assign(createMockSessionModel(), { dispose });
    registry.register('model-a', model);
    registry.unregister('model-a');
    await registry.settleModelDisposals();

    registry.register('model-a', model);
    const lease = registry.acquireDispatchLease('model-a')!;
    registry.unregister('model-a', { dispose: true });
    registry.register('model-a', model);
    registry.releaseDispatchLease(lease.model);
    await registry.settleModelDisposals();
    expect(dispose).not.toHaveBeenCalled();
  });

  it('cancels a requested disposal when swap recovery revives an aliased binding', async () => {
    const registry = new ModelRegistry();
    const dispose = vi.fn(async () => undefined);
    const model = Object.assign(createMockSessionModel(), { dispose });
    registry.register('model-a', model);
    registry.register('alias', model);

    registry.unregister('model-a', { dispose: true });
    registry.register('model-a', model);
    registry.unregister('alias');
    registry.unregister('model-a');
    await registry.settleModelDisposals();

    expect(dispose).not.toHaveBeenCalled();
  });

  it('returns false when unregistering a non-existent model', () => {
    const registry = new ModelRegistry();
    expect(registry.unregister('nonexistent')).toBe(false);
  });

  it('hasStreamSupport returns true for session-capable models', () => {
    const registry = new ModelRegistry();
    const streamModel = createMockSessionModel();

    expect(registry.hasStreamSupport(streamModel)).toBe(true);
  });

  it('hasStreamSupport returns false for objects without chatStreamSessionStart method', () => {
    const registry = new ModelRegistry();
    const noStreamModel = {
      chatSessionStart: vi.fn(),
      chatSessionContinue: vi.fn(),
      chatSessionContinueTool: vi.fn(),
      chatStreamSessionContinue: vi.fn(),
      chatStreamSessionContinueTool: vi.fn(),
      resetCaches: vi.fn(),
    } as unknown as SessionCapableModel;

    expect(registry.hasStreamSupport(noStreamModel)).toBe(false);
  });

  it('hasStreamSupport returns false when chatStreamSessionStart is not a function', () => {
    const registry = new ModelRegistry();
    const badStreamModel = {
      ...createMockSessionModel(),
      chatStreamSessionStart: 'not-a-function',
    } as unknown as SessionCapableModel;

    expect(registry.hasStreamSupport(badStreamModel)).toBe(false);
  });

  it('provisions a SessionRegistry alongside every registered model', () => {
    const registry = new ModelRegistry();
    registry.register('sess-model', createMockSessionModel());

    const sessReg = registry.getSessionRegistry('sess-model');
    expect(sessReg).toBeDefined();
    expect(sessReg!.size).toBe(0);
  });

  it('getSessionRegistry returns undefined for unknown model', () => {
    const registry = new ModelRegistry();
    expect(registry.getSessionRegistry('nonexistent')).toBeUndefined();
  });

  it('replaces the SessionRegistry when re-registering a model', () => {
    const registry = new ModelRegistry();
    registry.register('m', createMockSessionModel());
    const firstReg = registry.getSessionRegistry('m');
    registry.register('m', createMockSessionModel());
    const secondReg = registry.getSessionRegistry('m');

    expect(firstReg).toBeDefined();
    expect(secondReg).toBeDefined();
    expect(secondReg).not.toBe(firstReg);
  });

  it('listSessionRegistries returns one registry per registered model', () => {
    const registry = new ModelRegistry();
    registry.register('a', createMockSessionModel());
    registry.register('b', createMockSessionModel());

    const regs = registry.listSessionRegistries();
    expect(regs).toHaveLength(2);
  });

  it('listSessionRegistries returns empty array when no models are registered', () => {
    const registry = new ModelRegistry();
    expect(registry.listSessionRegistries()).toEqual([]);
  });

  describe('dispatch lease (Finding 1)', () => {
    it('defers binding teardown while a dispatch lease is held', () => {
      // The in-flight counter must keep the binding (and its
      // `SessionRegistry`, therefore its `execLock` FIFO mutex chain)
      // alive past an unregister() call that would otherwise fire the
      // final teardown. Without this guard, a
      // subsequent re-registration of the SAME model object before the
      // in-flight dispatch finishes would allocate a FRESH
      // `SessionRegistry` with an empty mutex chain, and a concurrent
      // request would race against the in-flight dispatch on the
      // shared native model.
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      registry.register('foo', model);

      const lease = registry.acquireDispatchLease('foo');
      expect(lease).toBeDefined();
      const leasedRegistry = lease!.registry;

      // Unregister mid-dispatch — refcount drops to zero but the
      // binding stays alive because a lease is outstanding.
      expect(registry.unregister('foo')).toBe(true);
      // The name is gone (it's unregistered), but the underlying
      // binding is still reachable to balance the lease.
      expect(registry.get('foo')).toBeUndefined();

      // Re-register the SAME model object under the same name: the
      // registry must revive the existing binding instead of
      // allocating a new one, so the session registry returned by
      // `getSessionRegistry` is identical to the one the lease holds.
      registry.register('foo', model);
      const revivedRegistry = registry.getSessionRegistry('foo');
      expect(revivedRegistry).toBe(leasedRegistry);

      // Release the lease — binding stays alive because the
      // re-registration bumped refCount back to 1.
      registry.releaseDispatchLease(lease!.model);
      expect(registry.getSessionRegistry('foo')).toBe(leasedRegistry);
    });

    it('finalizes teardown when the last lease releases after unregister', () => {
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      registry.register('foo', model);

      const lease = registry.acquireDispatchLease('foo');
      expect(lease).toBeDefined();
      const deferredRegistry = lease!.registry;

      // Unregister — refcount hits zero but teardown is deferred
      // because the lease is outstanding.
      expect(registry.unregister('foo')).toBe(true);

      // No re-registration. Release the lease: the deferred teardown
      // finalises now, and a fresh registration allocates a NEW
      // `SessionRegistry` because the previous binding has been
      // dropped from the identity map.
      registry.releaseDispatchLease(lease!.model);

      registry.register('foo', model);
      const freshRegistry = registry.getSessionRegistry('foo');
      expect(freshRegistry).toBeDefined();
      expect(freshRegistry).not.toBe(deferredRegistry);
    });

    it('shares the execLock mutex chain across lease + re-register so concurrent dispatches serialize', async () => {
      // End-to-end regression: the whole point of deferring teardown
      // is that the `withExclusive` mutex chain stays attached to the
      // SAME `SessionRegistry` object across the
      // unregister/re-register gap. Two overlapping dispatches — one
      // that acquired its lease before unregister, and one that
      // acquired after re-register — must therefore serialize on one
      // shared mutex, not race on two independent chains.
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      registry.register('foo', model);

      const leaseA = registry.acquireDispatchLease('foo');
      expect(leaseA).toBeDefined();
      const sessionRegA = leaseA!.registry;

      // Park a dispatch on sessionRegA.withExclusive via a gate.
      let releaseFirst!: () => void;
      const firstGate = new Promise<void>((resolve) => {
        releaseFirst = resolve;
      });
      let firstRan = false;
      let firstFinished = false;
      const firstPromise = sessionRegA.withExclusive(async () => {
        firstRan = true;
        await firstGate;
        firstFinished = true;
      });

      // Give the first dispatch a microtask to actually start.
      await Promise.resolve();
      expect(firstRan).toBe(true);

      // Unregister mid-dispatch and re-register the SAME model object.
      // Teardown must be deferred and the binding reused.
      expect(registry.unregister('foo')).toBe(true);
      registry.register('foo', model);
      const leaseB = registry.acquireDispatchLease('foo');
      expect(leaseB).toBeDefined();
      const sessionRegB = leaseB!.registry;
      // Shared binding invariant: both leases must expose the SAME
      // `SessionRegistry` object and therefore the SAME `execLock`.
      expect(sessionRegB).toBe(sessionRegA);

      // Fire a second dispatch on the revived registry. It must park
      // behind the first dispatch, NOT run concurrently.
      let secondStarted = false;
      const secondPromise = sessionRegB.withExclusive(async () => {
        secondStarted = true;
      });

      // Another microtask tick: the second dispatch should STILL be
      // parked because the first is still holding the mutex.
      await Promise.resolve();
      await Promise.resolve();
      expect(secondStarted).toBe(false);
      expect(firstFinished).toBe(false);

      // Release the first dispatch. The second one should run now.
      releaseFirst();
      await firstPromise;
      await secondPromise;
      expect(firstFinished).toBe(true);
      expect(secondStarted).toBe(true);

      // Release leases.
      registry.releaseDispatchLease(leaseA!.model);
      registry.releaseDispatchLease(leaseB!.model);
    });

    it('acquireDispatchLease returns undefined for unknown model', () => {
      const registry = new ModelRegistry();
      expect(registry.acquireDispatchLease('unknown')).toBeUndefined();
    });

    it('releaseDispatchLease is a no-op on an unknown model object', () => {
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      // Should not throw.
      expect(() => registry.releaseDispatchLease(model)).not.toThrow();
    });
  });

  describe('persist retention (iter-40 Finding 1)', () => {
    it('retainBinding defers teardown across unregister/re-register so the instance id survives', () => {
      // Persist retention is ORTHOGONAL to the dispatch lease: the lease releases
      // eagerly after `withExclusive` returns so a wedged `store.store(...)` cannot
      // pin abort listeners, and retainBinding keeps the binding's `modelInstanceId`
      // alive until every row the persist stamped has landed.
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      registry.register('foo', model);
      const originalId = registry.getInstanceId('foo');
      expect(typeof originalId).toBe('number');

      // Acquire + release the dispatch lease to model the eager-release path: the
      // dispatch is done, but retainBinding was called from the persist initiation
      // and we still hold a pending persist against the binding.
      const lease = registry.acquireDispatchLease('foo');
      expect(lease).toBeDefined();
      registry.retainBinding(lease!.model);
      registry.releaseDispatchLease(lease!.model);

      // Unregister then re-register the SAME model object.
      // Without retainBinding this would finalise teardown
      // (inFlight==0, refCount<=0) and the re-register would
      // mint a fresh id. With retainBinding teardown is
      // deferred and the re-register reuses the existing id.
      expect(registry.unregister('foo')).toBe(true);
      registry.register('foo', model);
      expect(registry.getInstanceId('foo')).toBe(originalId);

      // Release the persist retention. The binding stays
      // alive because the re-registration bumped refCount
      // back to 1; the id therefore remains stable.
      registry.releaseBinding(lease!.model);
      expect(registry.getInstanceId('foo')).toBe(originalId);
    });

    it('finalizes teardown only after BOTH the lease and the persist retention release', () => {
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      registry.register('foo', model);
      const originalId = registry.getInstanceId('foo');

      const lease = registry.acquireDispatchLease('foo');
      expect(lease).toBeDefined();
      registry.retainBinding(lease!.model);

      // Unregister with BOTH counters non-zero: teardown is
      // deferred on both axes.
      expect(registry.unregister('foo')).toBe(true);

      // Release the dispatch lease first. Teardown MUST stay
      // deferred because the persist retention is still held
      // — the row the persist is about to land still
      // references this id.
      registry.releaseDispatchLease(lease!.model);
      // Re-registering now must reuse the existing binding's
      // instance id because teardown has NOT finalised.
      registry.register('foo', model);
      expect(registry.getInstanceId('foo')).toBe(originalId);

      // Now unregister again, then drop the persist
      // retention. With refCount==0, inFlight==0, AND
      // pendingPersists reaching 0, teardown finalises and a
      // future registration mints a fresh id.
      expect(registry.unregister('foo')).toBe(true);
      registry.releaseBinding(lease!.model);
      registry.register('foo', model);
      expect(registry.getInstanceId('foo')).not.toBe(originalId);
    });

    it('retainBinding is a no-op on an unknown model object', () => {
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      expect(() => registry.retainBinding(model)).not.toThrow();
    });

    it('releaseBinding is a no-op on an unknown model object', () => {
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      expect(() => registry.releaseBinding(model)).not.toThrow();
    });

    it('releaseBinding without a matching retain is clamped to zero', () => {
      // Defensive invariant: a double-release (or an
      // unmatched release) must not drive pendingPersists
      // negative. The floor is clamped so an extra call is
      // a no-op rather than leaving the counter stuck below
      // zero (which would delay future legitimate teardown).
      const registry = new ModelRegistry();
      const model = createMockSessionModel();
      registry.register('foo', model);
      const originalId = registry.getInstanceId('foo');

      // Balanced retain/release — counter returns to 0.
      registry.retainBinding(model);
      registry.releaseBinding(model);
      // Extra releases beyond the matched pair must not
      // drop the counter negative, so a subsequent
      // unregister-only teardown STILL finalises (fresh id
      // on re-register proves teardown actually ran).
      registry.releaseBinding(model);
      registry.releaseBinding(model);
      expect(registry.unregister('foo')).toBe(true);
      registry.register('foo', model);
      expect(registry.getInstanceId('foo')).not.toBe(originalId);
    });
  });

  describe('binding release listener', () => {
    function listened(): { registry: ModelRegistry; count: () => number } {
      const registry = new ModelRegistry();
      let calls = 0;
      registry.setBindingReleaseListener(() => {
        calls += 1;
      });
      return { registry, count: () => calls };
    }

    it('fires once when the last name of a model goes, and not for a request with no drop', async () => {
      const { registry, count } = listened();
      registry.register('a', createMockSessionModel());
      const lease = registry.acquireDispatchLease('a')!;
      registry.releaseDispatchLease(lease.model);
      registry.unregister('a');
      await vi.waitFor(() => expect(count()).toBe(1));
      registry.register('b', createMockSessionModel());
      const other = registry.acquireDispatchLease('b')!;
      registry.releaseDispatchLease(other.model);
      registry.unregister('missing');
      registry.register('marker', createMockSessionModel());
      registry.unregister('marker');
      await vi.waitFor(() => expect(count()).toBe(2));
      expect(registry.get('b')).toBeDefined();
    });

    it('waits for the alias that still holds the model, and fires when the alias moves to another model', async () => {
      const { registry, count } = listened();
      const old = createMockSessionModel();
      registry.register('a', old);
      registry.register('mlx-local', old);
      const marker = createMockSessionModel();
      registry.register('marker', marker);
      registry.unregister('a');
      registry.unregister('marker');
      await vi.waitFor(() => expect(count()).toBe(1));
      registry.register('mlx-local', createMockSessionModel());
      await vi.waitFor(() => expect(count()).toBe(2));
    });

    it('waits for a dispatch lease and a persist retention on the dropped model', async () => {
      const { registry, count } = listened();
      const model = createMockSessionModel();
      registry.register('a', model);
      registry.register('marker', createMockSessionModel());
      const lease = registry.acquireDispatchLease('a')!;
      registry.retainBinding(model);
      registry.unregister('a');
      registry.unregister('marker');
      await vi.waitFor(() => expect(count()).toBe(1));
      registry.releaseDispatchLease(lease.model);
      registry.register('marker', createMockSessionModel());
      registry.unregister('marker');
      await vi.waitFor(() => expect(count()).toBe(2));
      registry.releaseBinding(model);
      await vi.waitFor(() => expect(count()).toBe(3));
    });

    it('fires only after the cached sessions of the dropped model are released', async () => {
      const { registry, count } = listened();
      let finishRelease = (): void => {};
      const releaseCacheOwner = vi.fn(
        () =>
          new Promise<void>((resolve) => {
            finishRelease = resolve;
          }),
      );
      const model = Object.assign(createMockSessionModel(), { releaseCacheOwner });
      registry.register('a', model);
      const sessions = registry.getSessionRegistry('a')!;
      const { session } = sessions.getOrCreate(null, null);
      await session.send('warm owner');
      sessions.adopt('warm-response', session, null);
      registry.register('marker', createMockSessionModel());

      registry.unregister('a');
      await vi.waitFor(() => expect(releaseCacheOwner).toHaveBeenCalledTimes(1));
      registry.unregister('marker');
      await vi.waitFor(() => expect(count()).toBe(1));
      finishRelease();
      await vi.waitFor(() => expect(count()).toBe(2));
    });
  });
});

describe('ModelRegistry.servedContext', () => {
  function modelWithLimits(hasMtpWeights: boolean) {
    const contextLimits = vi.fn(() => ({
      trainedWindowTokens: 262144,
      effectiveWindowTokens: 73696.5,
      pagedBlockCapacity: 0,
      pagedBlockSize: 16,
      kvFormat: 'bf16' as const,
    }));
    const model = Object.assign(createMockSessionModel(), { contextLimits, hasMtpWeights: () => hasMtpWeights });
    return { model, contextLimits };
  }

  // Mutation: read `contextLimits()` on every call → red (spy count).
  it('servedContext is the one window for every model', () => {
    const registry = new ModelRegistry();
    const draft = modelWithLimits(true);
    registry.register('draft', draft.model);
    registry.register('alias', draft.model);
    expect(registry.servedContext('draft')).toEqual({ windowTokens: 73696, kvFormat: 'bf16' });
    expect(registry.servedContext('alias')).toEqual({ windowTokens: 73696, kvFormat: 'bf16' });

    const plain = modelWithLimits(false);
    registry.register('plain', plain.model);
    expect(registry.servedContext('plain')).toEqual({ windowTokens: 73696, kvFormat: 'bf16' });

    const ar = modelWithLimits(true);
    registry.register('ar', ar.model, { samplingDefaults: { enableMtp: false } });
    expect(registry.servedContext('ar')).toEqual({ windowTokens: 73696, kvFormat: 'bf16' });

    registry.unregister('draft');
    expect(registry.servedContext('draft')).toBeUndefined();
    expect(registry.servedContext('alias')).toEqual({ windowTokens: 73696, kvFormat: 'bf16' });
    registry.unregister('alias');
    expect(registry.servedContext('alias')).toBeUndefined();
    expect(registry.servedContext('missing')).toBeUndefined();
    expect(registry.servedContext('ar')).toBeDefined();
    expect(draft.contextLimits).toHaveBeenCalledTimes(1);
    expect(ar.contextLimits).toHaveBeenCalledTimes(1);

    expect(registry.list().find((entry) => entry.id === 'plain')).toMatchObject({
      context_window: 73696,
      max_model_len: 73696,
      context_length: 73696,
    });
  });

  // Mutation: let the trace wrapper read `contextLimits()` itself → red (spy count).
  it('hands the served window to the binding once, for its traces', () => {
    const registry = new ModelRegistry();
    const served = modelWithLimits(false);
    registry.register('served', served.model);
    registry.register('served-alias', served.model);
    expect(registry.getSessionRegistry('served-alias')!.servedWindowTokens).toBe(73696);
    expect(registry.listResidentModels()[0]!.sessions.servedWindowTokens).toBe(73696);
    expect(served.contextLimits).toHaveBeenCalledTimes(1);

    registry.register('bare', createMockSessionModel());
    expect(registry.getSessionRegistry('bare')!.servedWindowTokens).toBeUndefined();
  });

  it('emits api_backend, model_family, and reasoning_efforts in registry.list() from identity/class/template, and omits efforts when unsupported', () => {
    const qwen36Dir = mkdtempSync(join(tmpdir(), 'mlx-reg-qwen36-'));
    const qwen38Dir = mkdtempSync(join(tmpdir(), 'mlx-reg-qwen38-'));
    const qwen4Dir = mkdtempSync(join(tmpdir(), 'mlx-reg-qwen4-'));
    const flashNextDir = mkdtempSync(join(tmpdir(), 'mlx-reg-flash-next-'));
    try {
      writeFileSync(
        join(qwen36Dir, 'chat_template.jinja'),
        '{%- if enable_thinking is false -%}<think>\n</think>{%- endif -%}',
      );
      writeFileSync(
        join(qwen38Dir, 'chat_template.jinja'),
        "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}",
      );
      writeFileSync(
        join(qwen4Dir, 'chat_template.jinja'),
        "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}",
      );
      writeFileSync(
        join(flashNextDir, 'chat_template.jinja'),
        "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}",
      );

      const registry = new ModelRegistry();

      // Qwen3.8 checkpoint (template has resolved_reasoning_effort + xhigh) → 5-level efforts.
      const qwen38Mock = Object.assign(createMockSessionModel(), { modelAssetsPath: () => qwen38Dir });
      registry.register('Qwen3.8-27B-UD-Q4_K_XL', qwen38Mock, {
        identity: { modelId: 'Qwen3.8-27B-UD-Q4_K_XL', modelType: 'qwen3_5', contextWindow: 262144 },
      });
      registry.register('claude-sonnet-4-5', qwen38Mock);

      // Qwen4-35B-A3B checkpoint under qwen4_exp → 4-level efforts (High default).
      const qwen4Mock = Object.assign(createMockSessionModel(), { modelAssetsPath: () => qwen4Dir });
      registry.register('Qwen4-35B-A3B-UD-Q4_K_XL', qwen4Mock, {
        identity: { modelId: 'Qwen4-35B-A3B-UD-Q4_K_XL', modelType: 'qwen4_exp', contextWindow: 1048576 },
      });

      // Qwen3.8-Flash-Next checkpoint under qwen4_exp → 5-level efforts (X-High default).
      const flashNextMock = Object.assign(createMockSessionModel(), { modelAssetsPath: () => flashNextDir });
      registry.register('Qwen3.8-Flash-Next-UD-Q4_K_XL', flashNextMock, {
        identity: { modelId: 'Qwen3.8-Flash-Next-UD-Q4_K_XL', modelType: 'qwen4_exp', contextWindow: 262144 },
      });

      // Qwen3.6 checkpoint (binary enable_thinking template) → binary [Off, High] efforts.
      class Qwen35Model {}
      const qwen36Mock = Object.assign(Object.create(Qwen35Model.prototype), createMockSessionModel(), {
        modelAssetsPath: () => qwen36Dir,
      }) as SessionCapableModel;
      registry.register('Qwen3.6-27B', qwen36Mock);

      // Direct registration without explicit identity infers family from the known wrapper class name.
      class HyV4FlashModel {}
      const hy4 = Object.assign(
        Object.create(HyV4FlashModel.prototype),
        createMockSessionModel(),
      ) as SessionCapableModel;
      registry.register('hy4-direct', hy4);

      class Qwen3MoeModel {}
      const qwen3Moe = Object.assign(
        Object.create(Qwen3MoeModel.prototype),
        createMockSessionModel(),
      ) as SessionCapableModel;
      registry.register('qwen3-moe-direct', qwen3Moe);

      // Unknown identity modelType and bare plain-object mocks must still pin api_backend='messages'
      // without advertising reasoning_efforts.
      registry.register('bare-mock', createMockSessionModel());
      registry.register('foreign-model', createMockSessionModel(), {
        identity: { modelId: 'foreign-model', modelType: 'unknown_family', contextWindow: 8192 },
      });

      // Decision models must never advertise reasoning_efforts.
      registry.registerDecision('clef-decision', { kind: 'decision', decideRaw: vi.fn() } as never, {
        identity: { modelId: 'clef-decision', modelType: 'clef', contextWindow: 16384 },
      });

      const byId = new Map(registry.list().map((entry) => [entry.id, entry]));

      expect(byId.get('Qwen3.8-27B-UD-Q4_K_XL')).toMatchObject({
        owned_by: 'mlx-node',
        api_backend: 'messages',
        model_family: 'qwen3_5',
        reasoning_efforts: [
          { value: 'none', label: 'Off' },
          { value: 'low', label: 'Low' },
          { value: 'medium', label: 'Medium' },
          { value: 'high', label: 'High', default: true },
          { value: 'xhigh', label: 'X-High' },
        ],
      });
      expect(byId.get('claude-sonnet-4-5')?.reasoning_efforts).toEqual(
        byId.get('Qwen3.8-27B-UD-Q4_K_XL')?.reasoning_efforts,
      );
      expect(byId.get('Qwen3.6-27B')).toMatchObject({
        owned_by: 'mlx-node',
        api_backend: 'messages',
        model_family: 'qwen3_5',
        reasoning_efforts: [
          { value: 'none', label: 'Off' },
          { value: 'high', label: 'High', default: true },
        ],
      });
      expect(byId.get('Qwen4-35B-A3B-UD-Q4_K_XL')).toMatchObject({
        owned_by: 'mlx-node',
        api_backend: 'messages',
        model_family: 'qwen4_exp',
        reasoning_efforts: [
          { value: 'none', label: 'Off' },
          { value: 'low', label: 'Low' },
          { value: 'high', label: 'High', default: true },
          { value: 'xhigh', label: 'X-High' },
        ],
      });
      expect(byId.get('Qwen3.8-Flash-Next-UD-Q4_K_XL')).toMatchObject({
        owned_by: 'mlx-node',
        api_backend: 'messages',
        model_family: 'qwen4_exp',
        reasoning_efforts: [
          { value: 'none', label: 'Off' },
          { value: 'low', label: 'Low' },
          { value: 'medium', label: 'Medium' },
          { value: 'high', label: 'High' },
          { value: 'xhigh', label: 'X-High', default: true },
        ],
      });
      expect(byId.get('hy4-direct')).toMatchObject({
        owned_by: 'mlx-node',
        api_backend: 'messages',
        model_family: 'hy_v4_flash',
        reasoning_efforts: [
          { value: 'none', label: 'Off' },
          { value: 'low', label: 'Low' },
          { value: 'high', label: 'High', default: true },
          { value: 'max', label: 'Max' },
        ],
      });
      expect(byId.get('qwen3-moe-direct')).toMatchObject({
        owned_by: 'mlx-node',
        api_backend: 'messages',
        model_family: 'qwen3_moe',
        reasoning_efforts: [
          { value: 'none', label: 'Off' },
          { value: 'high', label: 'High', default: true },
        ],
      });
      expect(byId.get('bare-mock')?.api_backend).toBe('messages');
      expect('reasoning_efforts' in byId.get('bare-mock')!).toBe(false);
      expect('model_family' in byId.get('bare-mock')!).toBe(false);
      expect(byId.get('foreign-model')?.api_backend).toBe('messages');
      expect('reasoning_efforts' in byId.get('foreign-model')!).toBe(false);
      expect('reasoning_efforts' in byId.get('clef-decision')!).toBe(false);

      expect(registry.modelFamily('Qwen3.8-27B-UD-Q4_K_XL')).toBe('qwen3_5');
      expect(registry.modelFamily('hy4-direct')).toBe('hy_v4_flash');
      expect(registry.modelFamily('qwen3-moe-direct')).toBe('qwen3_moe');
      expect(registry.modelFamily('bare-mock')).toBeUndefined();
      expect(registry.modelFamily('foreign-model')).toBeUndefined();
      expect(registry.reasoningEfforts('Qwen3.8-27B-UD-Q4_K_XL')).toEqual(
        byId.get('Qwen3.8-27B-UD-Q4_K_XL')?.reasoning_efforts,
      );
      expect(registry.reasoningEfforts('bare-mock')).toBeUndefined();
    } finally {
      rmSync(qwen36Dir, { recursive: true, force: true });
      rmSync(qwen38Dir, { recursive: true, force: true });
      rmSync(qwen4Dir, { recursive: true, force: true });
      rmSync(flashNextDir, { recursive: true, force: true });
    }
  });

  it('survives throwing modelAssetsPath() with fallback metadata and preserves the existing binding when contextLimits() throws during replacement', () => {
    const registry = new ModelRegistry();

    const original = createMockSessionModel();
    registry.register('slot', original, {
      identity: { modelId: 'slot', modelType: 'hy_v4_flash', contextWindow: 262144 },
    });
    const originalInstanceId = registry.getInstanceId('slot');

    // A replacement whose `contextLimits()` throws must leave the previous
    // registration intact, listed, and able to acquire a dispatch lease.
    const throwingLimits = Object.assign(createMockSessionModel(), {
      contextLimits: () => {
        throw new Error('native contextLimits failure');
      },
    });
    expect(() =>
      registry.register('slot', throwingLimits, {
        identity: { modelId: 'slot', modelType: 'qwen3_5', contextWindow: 262144 },
      }),
    ).toThrow('native contextLimits failure');

    expect(registry.get('slot')).toBe(original);
    expect(registry.getInstanceId('slot')).toBe(originalInstanceId);
    expect(registry.modelFamily('slot')).toBe('hy_v4_flash');
    expect(registry.list().map((entry) => entry.id)).toEqual(['slot']);
    const originalLease = registry.acquireDispatchLease('slot');
    expect(originalLease).toBeDefined();
    expect(originalLease!.model).toBe(original);
    expect(originalLease!.instanceId).toBe(originalInstanceId);
    expect(originalLease!.modelFamily).toBe('hy_v4_flash');
    registry.releaseDispatchLease(originalLease!.model);

    // A replacement whose optional `modelAssetsPath()` throws still registers
    // cleanly, falling back to the family's default binary reasoning efforts.
    const throwingAssets = Object.assign(createMockSessionModel(), {
      modelAssetsPath: () => {
        throw new Error('assets path unavailable');
      },
    });
    registry.register('slot', throwingAssets, {
      identity: { modelId: 'slot', modelType: 'qwen3_5', contextWindow: 262144 },
    });

    expect(registry.get('slot')).toBe(throwingAssets);
    expect(registry.modelFamily('slot')).toBe('qwen3_5');
    expect(registry.reasoningEfforts('slot')).toEqual([
      { value: 'none', label: 'Off' },
      { value: 'high', label: 'High', default: true },
    ]);
    const replacementLease = registry.acquireDispatchLease('slot');
    expect(replacementLease).toBeDefined();
    expect(replacementLease!.model).toBe(throwingAssets);
    expect(replacementLease!.modelFamily).toBe('qwen3_5');
    registry.releaseDispatchLease(replacementLease!.model);
  });
});
