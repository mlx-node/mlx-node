import type { ChatResult } from '@mlx-node/core';
import { ChatSession, type SessionCapableModel } from '@mlx-node/lm/chat-session';
import { QueueFullError, SessionRegistry } from '@mlx-node/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import { queueRejections } from '../../packages/server/src/queue-rejections.js';

/**
 * Build a minimal `SessionCapableModel` stub whose methods return
 * predictable `ChatResult` / `ChatStreamEvent` shapes. The mock only
 * needs to satisfy the structural shape well enough for
 * `new ChatSession(mock)` to be constructable — the registry's unit
 * tests never actually drive a turn through the session.
 */
function makeMockModel(): SessionCapableModel {
  const result: ChatResult = {
    text: 'ok',
    toolCalls: [],
    thinking: undefined,
    thinkingEnabled: true,
    numTokens: 1,
    promptTokens: 1,
    reasoningTokens: 0,
    finishReason: 'eos',
    rawText: 'ok',
    cachedTokens: 0,
  };
  const finalEvent = {
    text: 'ok',
    done: true as const,
    finishReason: 'eos',
    toolCalls: [],
    thinkingEnabled: true,
    thinking: null,
    numTokens: 1,
    promptTokens: 1,
    reasoningTokens: 0,
    rawText: 'ok',
  };
  return {
    chatSessionStart: async () => result,
    chatSessionContinue: async () => result,
    chatSessionContinueTool: async () => result,
    // eslint-disable-next-line @typescript-eslint/require-await
    chatStreamSessionStart: async function* () {
      yield finalEvent;
    },
    // eslint-disable-next-line @typescript-eslint/require-await
    chatStreamSessionContinue: async function* () {
      yield finalEvent;
    },
    // eslint-disable-next-line @typescript-eslint/require-await
    chatStreamSessionContinueTool: async function* () {
      yield finalEvent;
    },
    resetCaches: () => Promise.resolve(),
    releaseCacheOwner: vi.fn().mockResolvedValue(undefined),
  } as unknown as SessionCapableModel;
}

function releaseOwnerSpy(model: SessionCapableModel): ReturnType<typeof vi.fn> {
  return Reflect.get(model, 'releaseCacheOwner') as ReturnType<typeof vi.fn>;
}

describe('SessionRegistry', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-01-01T00:00:00Z'));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('getOrCreate(null) returns a fresh session without caching', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });

    const { session, hit } = reg.getOrCreate(null, null);

    expect(session).toBeInstanceOf(ChatSession);
    expect(hit).toBe(false);
    expect(reg.size).toBe(0);
  });

  it('getOrCreate on a missing key returns a fresh session without caching', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });

    const { session, hit } = reg.getOrCreate('resp_missing', null);

    expect(session).toBeInstanceOf(ChatSession);
    expect(hit).toBe(false);
    expect(reg.size).toBe(0);
  });

  it('adopt inserts a session and getOrCreate leases it out on hit (single-use)', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const s1 = new ChatSession(model);

    reg.adopt('resp_1', s1, null);

    expect(reg.size).toBe(1);
    // First hit returns the cached instance and flags `hit: true`.
    const hit1 = reg.getOrCreate('resp_1', null);
    expect(hit1.session).toBe(s1);
    expect(hit1.hit).toBe(true);
    // ...and the entry is now GONE (lease semantics).
    expect(reg.size).toBe(0);
    // A subsequent lookup against the same id misses and returns a
    // fresh ChatSession — cold replay responsibility is on the caller.
    const miss = reg.getOrCreate('resp_1', null);
    expect(miss.session).not.toBe(s1);
    expect(miss.session).toBeInstanceOf(ChatSession);
    expect(miss.hit).toBe(false);
  });

  it('overlapping getOrCreate against the same id cannot share a live session', () => {
    // Regression for the ChatSession single-flight race: two requests
    // referencing the same `previous_response_id` must not both receive
    // the same live ChatSession object. The first wins the lease, the
    // second misses and cold-replays.
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const s1 = new ChatSession(model);
    reg.adopt('resp_concurrent', s1, null);

    const a = reg.getOrCreate('resp_concurrent', null);
    const b = reg.getOrCreate('resp_concurrent', null);

    expect(a.session).toBe(s1);
    expect(a.hit).toBe(true);
    // The second caller gets an independent fresh session — it is
    // responsible for priming/cold-replaying from the ResponseStore.
    expect(b.session).not.toBe(s1);
    expect(b.session).toBeInstanceOf(ChatSession);
    expect(b.hit).toBe(false);
    expect(reg.size).toBe(0);
  });

  it('getOrCreate with matching instructions returns the cached session', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const s1 = new ChatSession(model);

    reg.adopt('resp_1', s1, 'be brief');
    const got = reg.getOrCreate('resp_1', 'be brief');
    expect(got.session).toBe(s1);
    expect(got.hit).toBe(true);
  });

  it('getOrCreate with mismatched instructions evicts and returns a fresh session', () => {
    // A cache hit with new `instructions` must fall through to cold replay; otherwise
    // a warmed session reuses stale system context while a cold miss replays the new one.
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const s1 = new ChatSession(model);

    reg.adopt('resp_1', s1, 'be brief');
    const got = reg.getOrCreate('resp_1', 'be verbose');

    expect(got.session).not.toBe(s1);
    expect(got.session).toBeInstanceOf(ChatSession);
    expect(got.hit).toBe(false);
    // Entry was evicted by the mismatch check.
    expect(reg.size).toBe(0);
  });

  it('null instructions match null instructions', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const s1 = new ChatSession(model);

    reg.adopt('resp_1', s1, null);
    const got = reg.getOrCreate('resp_1', null);
    expect(got.session).toBe(s1);
    expect(got.hit).toBe(true);
  });

  it('adopt(..., null) then getOrCreate(..., "foo") is a mismatch', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const s1 = new ChatSession(model);

    reg.adopt('resp_1', s1, null);
    const got = reg.getOrCreate('resp_1', 'be brief');

    expect(got.session).not.toBe(s1);
    expect(got.session).toBeInstanceOf(ChatSession);
    expect(got.hit).toBe(false);
    expect(reg.size).toBe(0);
  });

  it('adopt(..., "foo") then getOrCreate(..., null) is a mismatch', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const s1 = new ChatSession(model);

    reg.adopt('resp_1', s1, 'be brief');
    const got = reg.getOrCreate('resp_1', null);

    expect(got.session).not.toBe(s1);
    expect(got.session).toBeInstanceOf(ChatSession);
    expect(got.hit).toBe(false);
    expect(reg.size).toBe(0);
  });

  it.each([
    ['a changed salt', 'tenant-b/high-entropy-secret'],
    ['an omitted salt', null],
  ])('treats %s as a tier-1 warm-session mismatch', async (_label, requestedCacheSalt) => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const warm = new ChatSession(model);
    await warm.send('seed owner');

    reg.adopt('resp_1', warm, null, null, 'tenant-a/high-entropy-secret');
    const got = reg.getOrCreate('resp_1', null, null, requestedCacheSalt);

    expect(got.session).not.toBe(warm);
    expect(got.hit).toBe(false);
    expect(reg.size).toBe(0);
    await reg.flushPendingDisposals();
    expect(releaseOwnerSpy(model)).toHaveBeenCalledTimes(1);
  });

  it('keeps a twice-failed disposal visible to pendingDisposalCount until a later flush settles it', async () => {
    // Regression for the stage-1 e2e gate: flushPendingDisposals retries a
    // failed disposal once per call and then returns with the session back
    // in failedDisposals and pendingDisposals empty. A quiescence probe that
    // only counted in-flight disposals would read zero while a release is
    // still owed, and a later request's flush could land that release after
    // the probe passed.
    const model = makeMockModel();
    releaseOwnerSpy(model)
      .mockRejectedValueOnce(new Error('native release failed (1)'))
      .mockRejectedValueOnce(new Error('native release failed (2)'));
    const reg = new SessionRegistry({ model });
    const warm = new ChatSession(model);
    await warm.send('seed owner');

    reg.adopt('resp_1', warm, null, null, 'tenant-a/high-entropy-secret');
    reg.getOrCreate('resp_1', null, null, 'tenant-b/high-entropy-secret');

    // First flush: initial attempt + its one bounded retry both reject.
    await reg.flushPendingDisposals();
    expect(releaseOwnerSpy(model)).toHaveBeenCalledTimes(2);
    expect(reg.pendingDisposalCount).toBe(1);

    // The next flush retries the owed release; the mock now resolves.
    await reg.flushPendingDisposals();
    expect(releaseOwnerSpy(model)).toHaveBeenCalledTimes(3);
    expect(reg.pendingDisposalCount).toBe(0);
  });

  it('leases a tier-1 warm session when cache salts are equal', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const warm = new ChatSession(model);

    reg.adopt('resp_1', warm, null, null, 'tenant-a/high-entropy-secret');
    const got = reg.getOrCreate('resp_1', null, null, 'tenant-a/high-entropy-secret');

    expect(got.session).toBe(warm);
    expect(got.hit).toBe(true);
  });

  it('treats cache salt as part of non-paged Messages warm-any compatibility', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const warm = new ChatSession(model);
    await warm.send('seed owner');

    reg.adopt('__msg_warm__', warm, 'system', null, 'tenant-a/high-entropy-secret');
    const got = reg.getOrCreateWarmAny('system', 'tenant-b/high-entropy-secret');

    expect(got.session).not.toBe(warm);
    expect(got.hit).toBe(false);
    await reg.flushPendingDisposals();
    expect(releaseOwnerSpy(model)).toHaveBeenCalledTimes(1);
  });

  it('evicts entries whose TTL has expired on lookup', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, ttlSec: 60 });
    const s1 = new ChatSession(model);

    reg.adopt('resp_1', s1, null);
    expect(reg.size).toBe(1);

    // Advance past the TTL window.
    vi.advanceTimersByTime(61 * 1000);

    const got = reg.getOrCreate('resp_1', null);
    expect(got.session).not.toBe(s1);
    expect(got.session).toBeInstanceOf(ChatSession);
    expect(got.hit).toBe(false);
    expect(reg.size).toBe(0);
  });

  it('adopt evicts any prior entry under the single-warm invariant', () => {
    // Native KV state for one SessionCapableModel is a single shared
    // mutable resource — at most ONE cached `ChatSession` wrapper can
    // reflect that state at a time. `adopt` therefore clears the map
    // before inserting so a later `getOrCreate` cannot hand out a
    // wrapper whose assumed state has been stomped by a turn on
    // another entry. This test pins that contract: adopting B MUST
    // drop A, and a later lookup against A MUST miss and cold-replay.
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const sA = new ChatSession(model);
    const sB = new ChatSession(model);

    reg.adopt('a', sA, null);
    expect(reg.size).toBe(1);

    reg.adopt('b', sB, null);
    // B is live. A has been evicted.
    expect(reg.size).toBe(1);

    const aMiss = reg.getOrCreate('a', null);
    expect(aMiss.session).not.toBe(sA);
    expect(aMiss.session).toBeInstanceOf(ChatSession);
    expect(aMiss.hit).toBe(false);
    // Looking up 'a' cleared the map for the single-warm invariant
    // (every `getOrCreate` hand-off drops any other entry so the next
    // lookup cannot trip over a stale wrapper).
    expect(reg.size).toBe(0);
  });

  it('getOrCreate(null) clears any prior entry', () => {
    // The single-warm invariant: any `getOrCreate` call is about to
    // run a turn that overwrites the model's shared native KV cache,
    // so the registry drops whatever is left in the map.
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const sA = new ChatSession(model);

    reg.adopt('a', sA, null);
    expect(reg.size).toBe(1);

    const fresh = reg.getOrCreate(null, null);
    expect(fresh.session).toBeInstanceOf(ChatSession);
    expect(fresh.session).not.toBe(sA);
    expect(fresh.hit).toBe(false);
    expect(reg.size).toBe(0);
  });

  it('getOrCreate on a miss clears any prior entry', () => {
    // Same invariant via the lookup-miss path: the caller is about to
    // run a turn, so any leftover entry must be dropped regardless of
    // whether the lookup hit or missed.
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const sA = new ChatSession(model);

    reg.adopt('a', sA, null);
    expect(reg.size).toBe(1);

    const fresh = reg.getOrCreate('resp_unknown', null);
    expect(fresh.session).toBeInstanceOf(ChatSession);
    expect(fresh.session).not.toBe(sA);
    expect(fresh.hit).toBe(false);
    expect(reg.size).toBe(0);
  });

  it('disposes an evicted session but never disposes the session leased on a hit', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const evicted = new ChatSession(model);
    await evicted.send('evicted');
    reg.adopt('evicted', evicted, null);

    reg.getOrCreate(null, null);
    await reg.flushPendingDisposals();
    expect(releaseOwnerSpy(model)).toHaveBeenCalledTimes(1);

    const leased = new ChatSession(model);
    await leased.send('leased');
    reg.adopt('leased', leased, null);
    const hit = reg.getOrCreate('leased', null);
    await reg.flushPendingDisposals();
    expect(hit.session).toBe(leased);
    expect(releaseOwnerSpy(model)).toHaveBeenCalledTimes(1);
    await expect(leased.send('still usable')).resolves.toBeDefined();
  });

  it('disposes sessions removed by adopt replacement, drop, sweep, and clear', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, ttlSec: 60 });
    const makeOwnedSession = async (ownerId: string): Promise<ChatSession<SessionCapableModel>> => {
      const session = new ChatSession(model);
      await session.send(ownerId, { config: { cacheOwnerId: ownerId } });
      return session;
    };

    const replaced = await makeOwnedSession('replaced');
    const replacement = await makeOwnedSession('replacement');
    reg.adopt('old', replaced, null);
    reg.adopt('new', replacement, null);
    await reg.flushPendingDisposals();

    reg.drop('new');
    await reg.flushPendingDisposals();

    const expired = await makeOwnedSession('expired');
    reg.adopt('expired', expired, null);
    vi.advanceTimersByTime(61_000);
    reg.sweep();
    await reg.flushPendingDisposals();

    const cleared = await makeOwnedSession('cleared');
    reg.adopt('cleared', cleared, null);
    reg.clear();
    await reg.flushPendingDisposals();

    expect(releaseOwnerSpy(model).mock.calls.map(([ownerId]) => ownerId)).toEqual([
      'replaced',
      'replacement',
      'expired',
      'cleared',
    ]);
  });

  it('retries a disposal failure discovered while the flush is awaiting it', async () => {
    const model = makeMockModel();
    const releaseCacheOwner = releaseOwnerSpy(model);
    releaseCacheOwner.mockRejectedValueOnce(new Error('transient release failure')).mockResolvedValue(undefined);
    const reg = new SessionRegistry({ model });
    const session = new ChatSession(model);
    await session.send('owned', { config: { cacheOwnerId: 'owner-a' } });
    reg.adopt('owned', session, null);
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      reg.clear();
      await reg.flushPendingDisposals();
    } finally {
      consoleError.mockRestore();
    }

    expect(releaseCacheOwner.mock.calls.map(([ownerId]) => ownerId)).toEqual(['owner-a', 'owner-a']);
  });

  it('adopt overwrites an existing key and refreshes expiry', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, ttlSec: 60 });
    const s1 = new ChatSession(model);
    const s2 = new ChatSession(model);

    reg.adopt('resp_1', s1, null);
    // Advance near expiry so we can verify the TTL got refreshed.
    vi.advanceTimersByTime(50 * 1000);
    reg.adopt('resp_1', s2, null);

    expect(reg.size).toBe(1);
    expect(reg.getOrCreate('resp_1', null).session).toBe(s2);

    // (Re-adopt so a second lookup has something to find.)
    reg.adopt('resp_1', s2, null);

    // Original expiry was 60s after t=0; refreshed expiry is 60s after
    // t=50s, so at t=80s the entry should still be live.
    vi.advanceTimersByTime(30 * 1000);
    expect(reg.getOrCreate('resp_1', null).session).toBe(s2);
  });

  it('drop removes an entry and subsequent getOrCreate misses', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const s1 = new ChatSession(model);

    reg.adopt('resp_1', s1, null);
    reg.drop('resp_1');

    expect(reg.size).toBe(0);
    const got = reg.getOrCreate('resp_1', null);
    expect(got.session).not.toBe(s1);
    expect(got.session).toBeInstanceOf(ChatSession);
    expect(got.hit).toBe(false);

    // drop on an unknown key is a no-op.
    expect(() => reg.drop('nonexistent')).not.toThrow();
  });

  it('sweep drops the entry when its TTL has expired', () => {
    // Under the single-warm invariant the registry holds at most one
    // entry, so `sweep()` is effectively "check if the one entry is
    // stale and drop it if so". Scheduling sweep on an interval keeps
    // the map bounded even when no `getOrCreate` / `adopt` traffic
    // comes through after an entry goes stale.
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, ttlSec: 60 });
    const sA = new ChatSession(model);

    reg.adopt('a', sA, null);
    expect(reg.size).toBe(1);

    // Advance past the TTL window and sweep.
    vi.advanceTimersByTime(61 * 1000);
    reg.sweep();

    expect(reg.size).toBe(0);
    // Subsequent lookup misses and returns a fresh session.
    const got = reg.getOrCreate('a', null);
    expect(got.session).not.toBe(sA);
    expect(got.session).toBeInstanceOf(ChatSession);
    expect(got.hit).toBe(false);
  });

  it('sweep is a no-op when the entry is still fresh', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, ttlSec: 60 });
    const sA = new ChatSession(model);

    reg.adopt('a', sA, null);
    // Advance partially through the TTL window.
    vi.advanceTimersByTime(30 * 1000);
    reg.sweep();

    expect(reg.size).toBe(1);
    expect(reg.getOrCreate('a', null).session).toBe(sA);
  });

  it('clear empties the registry', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    reg.adopt('a', new ChatSession(model), null);

    expect(reg.size).toBe(1);
    reg.clear();
    expect(reg.size).toBe(0);
  });

  describe('withExclusive', () => {
    beforeEach(() => {
      // The withExclusive tests drive two concurrent dispatches
      // through microtask interleaving — fake timers from the
      // outer describe would stall the native-promise chain and
      // produce false serialization. Restore real timers just for
      // this block.
      vi.useRealTimers();
    });

    it('serializes two overlapping dispatches against the same registry', async () => {
      // `/v1/responses` and `/v1/messages` can arrive in overlapping ticks for the same
      // model; both dispatches hold a `ChatSession` pointing at the SAME shared native
      // model. The mutex must serialize them so at most one dispatch owns the model at
      // a time — otherwise concurrent primeHistory/send* calls clobber KV state.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model });

      const events: string[] = [];
      // The two closures both block on an externally controlled
      // promise so the test can pin the ordering. If the mutex
      // serialized correctly, the second dispatch does NOT
      // observe its own start event before the first has
      // resolved — only after `releaseA` fires.
      let releaseA!: () => void;
      const aDone = new Promise<void>((r) => {
        releaseA = r;
      });

      const dispatchA = reg.withExclusive(async () => {
        events.push('A:start');
        await aDone;
        events.push('A:end');
      });

      const dispatchB = reg.withExclusive(async () => {
        events.push('B:start');
        events.push('B:end');
      });

      // Yield to the microtask queue twice so any incorrect
      // interleaving would already have recorded both "A:start"
      // AND "B:start" here — B is still blocked on the chained
      // `prev` promise from the mutex, so only "A:start" is
      // visible.
      await Promise.resolve();
      await Promise.resolve();
      expect(events).toEqual(['A:start']);

      // Resolving A's gate lets A end, then releases B.
      releaseA();
      await dispatchA;
      await dispatchB;

      expect(events).toEqual(['A:start', 'A:end', 'B:start', 'B:end']);
    });

    it('releases the mutex when the closure throws', async () => {
      // A dispatch that errors out inside the lock must still
      // release so the next waiter is not stuck forever. The
      // `withExclusive` implementation uses a try/finally around
      // the closure specifically to cover this path.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model });

      const events: string[] = [];

      const failing = reg.withExclusive(async () => {
        events.push('fail:start');
        // Dummy await so the body is genuinely async.
        await Promise.resolve();
        throw new Error('boom');
      });

      const following = reg.withExclusive(async () => {
        events.push('ok:start');
        events.push('ok:end');
      });

      await expect(failing).rejects.toThrow('boom');
      await following;

      expect(events).toEqual(['fail:start', 'ok:start', 'ok:end']);
    });

    it('preserves FIFO ordering across three waiters', async () => {
      // Sanity check: the mutex is a FIFO chain, not a
      // "first-to-await-wins" race. Three overlapping dispatches
      // must run in the exact order they called `withExclusive`.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model });

      const events: string[] = [];
      const dispatches = [1, 2, 3].map((i) =>
        reg.withExclusive(async () => {
          events.push(`start:${i}`);
          // Yield twice so an incorrect implementation has a
          // chance to interleave with the other closures.
          await Promise.resolve();
          await Promise.resolve();
          events.push(`end:${i}`);
        }),
      );

      await Promise.all(dispatches);

      expect(events).toEqual(['start:1', 'end:1', 'start:2', 'end:2', 'start:3', 'end:3']);
    });

    it('queuedCount is 0 initially and tracks waiters while withExclusive calls are pending', async () => {
      // Admission-control observability: `queueDepth` must reflect the
      // count of callers WAITING for the mutex, not the one actively
      // running. A single dispatch parked behind a held-open closure
      // raises the counter by exactly one; once the holder releases,
      // the counter drops to zero (the next caller is now active, not
      // waiting).
      const model = makeMockModel();
      const reg = new SessionRegistry({ model });

      expect(reg.queueDepth).toBe(0);

      let releaseA!: () => void;
      const aDone = new Promise<void>((r) => {
        releaseA = r;
      });

      const dispatchA = reg.withExclusive(async () => {
        // The active holder does NOT contribute to `queueDepth` — it
        // already transitioned from waiting to running on entry.
        expect(reg.queueDepth).toBe(0);
        await aDone;
      });

      // Yield so A can enter the mutex and decrement past its own
      // waiting state.
      await Promise.resolve();
      await Promise.resolve();
      expect(reg.queueDepth).toBe(0);

      // Second caller queues behind A.
      const dispatchB = reg.withExclusive(async () => {
        // When B finally runs, it has also transitioned to active
        // and is no longer counted as queued.
        expect(reg.queueDepth).toBe(0);
      });

      // B is parked — it is the only waiter now.
      await Promise.resolve();
      await Promise.resolve();
      expect(reg.queueDepth).toBe(1);

      // Release A, let B run through.
      releaseA();
      await dispatchA;
      await dispatchB;

      expect(reg.queueDepth).toBe(0);
    });

    it('throws QueueFullError when queue exceeds maxQueueDepth', async () => {
      // Cap semantics: `maxQueueDepth = N` permits one running
      // dispatch plus N waiting dispatches. The (N+1)th waiter is
      // rejected synchronously with `QueueFullError`.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

      let releaseA!: () => void;
      const aDone = new Promise<void>((r) => {
        releaseA = r;
      });

      // A becomes the active holder.
      const dispatchA = reg.withExclusive(async () => {
        await aDone;
      });
      await Promise.resolve();
      await Promise.resolve();

      // B queues behind A — within the cap (1 waiting).
      const dispatchB = reg.withExclusive(async () => {
        // no-op
      });
      await Promise.resolve();

      // C would be the SECOND waiter (cap is 1); admission is
      // rejected synchronously before any await.
      expect(() => reg.withExclusive(async () => {})).toThrowError(QueueFullError);

      // The rejection path MUST NOT mutate the queued counter — the
      // queue depth is still exactly 1 (just B).
      expect(reg.queueDepth).toBe(1);

      releaseA();
      await dispatchA;
      await dispatchB;
    });

    it('counts a rejection when the queue is full', async () => {
      const reg = new SessionRegistry({ model: makeMockModel(), maxQueueDepth: 0 });
      let releaseA!: () => void;
      const aDone = new Promise<void>((r) => {
        releaseA = r;
      });
      const dispatchA = reg.withExclusive(async () => {
        await aDone;
      });
      await Promise.resolve();
      const before = queueRejections();
      expect(() => reg.withExclusive(async () => {})).toThrowError(QueueFullError);
      expect(queueRejections()).toBe(before + 1);
      releaseA();
      await dispatchA;
    });

    it('activeDispatches counts running holders in both lanes', async () => {
      const exclusive = new SessionRegistry({ model: makeMockModel() });
      const batched = new SessionRegistry({ model: makeMockModel(), maxConcurrentDispatches: 4 });
      const gates: Array<() => void> = [];
      const hold = () =>
        new Promise<void>((r) => {
          gates.push(r);
        });
      expect(exclusive.activeDispatches).toBe(0);
      expect(batched.activeDispatches).toBe(0);

      const ex1 = exclusive.withExclusive(hold);
      const ex2 = exclusive.withExclusive(async () => {});
      const b1 = batched.withAdmission(hold);
      const b2 = batched.withAdmission(hold);
      await Promise.resolve();
      await Promise.resolve();
      // One runner plus one waiter on the exclusive lane; two runners on the batched lane.
      expect(exclusive.activeDispatches).toBe(1);
      expect(exclusive.queueDepth).toBe(1);
      expect(batched.activeDispatches).toBe(2);

      for (const release of gates) release();
      await Promise.all([ex1, ex2, b1, b2]);
      expect(exclusive.activeDispatches).toBe(0);
      expect(batched.activeDispatches).toBe(0);
    });

    it('reports queue depth separately from the combined admission footprint', async () => {
      const model = makeMockModel();
      const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

      let releaseA!: () => void;
      const aDone = new Promise<void>((r) => {
        releaseA = r;
      });

      const dispatchA = reg.withExclusive(async () => {
        await aDone;
      });
      await Promise.resolve();

      const dispatchB = reg.withExclusive(async () => {});
      await Promise.resolve();

      let caught: unknown;
      try {
        await reg.withExclusive(async () => {});
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(QueueFullError);
      const queueErr = caught as QueueFullError;
      expect(queueErr.queueDepth).toBe(1);
      expect(queueErr.preDispatchAdmissions).toBe(0);
      expect(queueErr.admissionFootprint).toBe(1);
      expect(queueErr.limit).toBe(1);
      expect(queueErr.message).toContain('1 queued, 0 pre-dispatch');

      releaseA();
      await dispatchA;
      await dispatchB;
    });

    it('queuedCount decrements after a rejected waiter releases', async () => {
      // A rejected waiter did not actually queue, so the counter
      // stays stable. After the current holder + legitimate waiters
      // drain, `queueDepth` returns to 0 so the next burst of traffic
      // can refill from 0 (rather than silently carrying drift from
      // the rejected attempt).
      const model = makeMockModel();
      const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

      let releaseA!: () => void;
      const aDone = new Promise<void>((r) => {
        releaseA = r;
      });

      const dispatchA = reg.withExclusive(async () => {
        await aDone;
      });
      await Promise.resolve();

      const dispatchB = reg.withExclusive(async () => {});
      await Promise.resolve();
      expect(reg.queueDepth).toBe(1);

      // Rejected admission does not increment.
      expect(() => reg.withExclusive(async () => {})).toThrowError(QueueFullError);
      expect(reg.queueDepth).toBe(1);

      releaseA();
      await dispatchA;
      await dispatchB;

      // Queue fully drained.
      expect(reg.queueDepth).toBe(0);

      // A fresh waiter can now queue again — the cap's slot is free.
      let releaseC!: () => void;
      const cDone = new Promise<void>((r) => {
        releaseC = r;
      });
      const dispatchC = reg.withExclusive(async () => {
        await cDone;
      });
      await Promise.resolve();
      await Promise.resolve();
      // D now queues within cap.
      const dispatchD = reg.withExclusive(async () => {});
      await Promise.resolve();
      expect(reg.queueDepth).toBe(1);
      releaseC();
      await dispatchC;
      await dispatchD;
    });

    it('burst Promise.all([fn, fn]) with maxQueueDepth=1 admits both (runner + 1 waiter)', async () => {
      // Synchronous-burst regression: two callers entering `withExclusive`
      // in the same microtask under `maxQueueDepth=1`. The first is the
      // runner slot (idle chain), the second is the single allowed waiter —
      // neither should see `QueueFullError`.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

      const events: string[] = [];
      const runSlot = async () => {
        events.push('start');
        await Promise.resolve();
        events.push('end');
      };

      await expect(Promise.all([reg.withExclusive(runSlot), reg.withExclusive(runSlot)])).resolves.toEqual([
        undefined,
        undefined,
      ]);

      // FIFO order preserved — the second call only starts after the first
      // finishes.
      expect(events).toEqual(['start', 'end', 'start', 'end']);
      expect(reg.queueDepth).toBe(0);
    });

    it('burst Promise.all([fn, fn, fn]) with maxQueueDepth=1 throws QueueFullError on the 3rd', async () => {
      // The cap bites on the second waiter, not the first. With cap=1,
      // runner + 1 waiter is fine; adding a third caller in the same burst
      // rejects synchronously — `withExclusive` is not async so the throw
      // lands on the caller's stack before the array literal finishes.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

      const noop = async () => {};

      // Admit runner (A) + one waiter (B) first — these are the legitimate
      // slots under `maxQueueDepth = 1`.
      const dispatchA = reg.withExclusive(noop);
      const dispatchB = reg.withExclusive(noop);

      // The third synchronous admission exceeds the cap.
      let caught: unknown;
      try {
        void reg.withExclusive(noop);
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(QueueFullError);
      expect((caught as QueueFullError).queueDepth).toBe(1);
      expect((caught as QueueFullError).admissionFootprint).toBe(1);
      expect((caught as QueueFullError).limit).toBe(1);

      // A and B still drain cleanly; the rejected 3rd never entered the
      // chain and therefore left no bookkeeping to unwind.
      await dispatchA;
      await dispatchB;
      expect(reg.queueDepth).toBe(0);
    });

    it('burst Promise.all([fn]) with maxQueueDepth=1 admits as runner (queuedCount stays 0)', async () => {
      // A lone caller into an idle chain is the runner slot — it does not
      // touch `queuedCount` even while it is in the middle of running.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

      let releaseA!: () => void;
      const aDone = new Promise<void>((r) => {
        releaseA = r;
      });

      const dispatchA = reg.withExclusive(async () => {
        // Runner slot: queueDepth stays 0 while A is in flight.
        expect(reg.queueDepth).toBe(0);
        await aDone;
      });
      await Promise.resolve();
      await Promise.resolve();
      expect(reg.queueDepth).toBe(0);

      releaseA();
      await dispatchA;
      expect(reg.queueDepth).toBe(0);
    });

    it('under unbounded maxQueueDepth, burst Promise.all of N calls all succeed', async () => {
      // No cap means no ceiling on waiters — a synchronous burst of 32
      // should admit every one without throwing. One runner + 31 waiters.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model });

      const order: number[] = [];
      const dispatches = Array.from({ length: 32 }, (_, i) =>
        reg.withExclusive(async () => {
          order.push(i);
        }),
      );

      // Snapshot queue depth before any of them have had a chance to run —
      // the runner-slot caller is index 0 (not queued), the other 31 are
      // queued behind it.
      expect(reg.queueDepth).toBe(31);

      await Promise.all(dispatches);

      // FIFO across the whole burst.
      expect(order).toEqual(Array.from({ length: 32 }, (_, i) => i));
      expect(reg.queueDepth).toBe(0);
    });

    it('after chain drains, next call is admitted as runner again (execLock reset to initialLock)', async () => {
      // Without the `execLock === myLock` reset, a subsequent call after
      // full drain would observe a non-idle chain and admit itself as a
      // waiter — burning the cap for a slot it should own outright. This
      // test pins the reset by checking two separate bursts at cap=1.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

      // First burst: runner + waiter, both succeed.
      await Promise.all([reg.withExclusive(async () => {}), reg.withExclusive(async () => {})]);
      expect(reg.queueDepth).toBe(0);

      // Chain drained — next burst must also be admissible (runner +
      // waiter). If the reset failed, the second burst's first call would
      // be billed as a waiter and `Promise.all([fn, fn])` would reject.
      await Promise.all([reg.withExclusive(async () => {}), reg.withExclusive(async () => {})]);
      expect(reg.queueDepth).toBe(0);

      // And a single call after drain must be admitted as the runner
      // (queueDepth stays 0 throughout).
      const single = reg.withExclusive(async () => {
        expect(reg.queueDepth).toBe(0);
      });
      await single;
      expect(reg.queueDepth).toBe(0);
    });

    it('within-lifetime runner + waiter serialization order matches FIFO', async () => {
      // The fix must not weaken FIFO: the waiter's `fn` must not start
      // until the runner's `fn` has fully returned. Use a gate inside the
      // runner to pin that ordering explicitly.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model, maxQueueDepth: 4 });

      const events: string[] = [];
      let releaseRunner!: () => void;
      const runnerDone = new Promise<void>((r) => {
        releaseRunner = r;
      });

      const runnerPromise = reg.withExclusive(async () => {
        events.push('runner:start');
        await runnerDone;
        events.push('runner:end');
      });

      const waiterPromise = reg.withExclusive(async () => {
        events.push('waiter:start');
        events.push('waiter:end');
      });

      // Give both callers several microtask ticks to settle — the waiter
      // must still be parked behind `runnerDone`.
      for (let i = 0; i < 8; i += 1) {
        await Promise.resolve();
      }
      expect(events).toEqual(['runner:start']);

      releaseRunner();
      await runnerPromise;
      await waiterPromise;

      expect(events).toEqual(['runner:start', 'runner:end', 'waiter:start', 'waiter:end']);
    });

    it('unbounded mode (maxQueueDepth === undefined) never throws', async () => {
      // The default behaviour: with no cap configured, no amount of
      // queued waiters ever triggers `QueueFullError`. This pins the
      // opt-in contract — the feature MUST stay off by default.
      const model = makeMockModel();
      const reg = new SessionRegistry({ model });

      let releaseA!: () => void;
      const aDone = new Promise<void>((r) => {
        releaseA = r;
      });
      const dispatchA = reg.withExclusive(async () => {
        await aDone;
      });
      await Promise.resolve();

      const extras: Promise<void>[] = [];
      for (let i = 0; i < 64; i += 1) {
        // Every one of these MUST queue, not throw.
        extras.push(reg.withExclusive(async () => {}));
      }
      await Promise.resolve();
      expect(reg.queueDepth).toBe(64);

      releaseA();
      await dispatchA;
      await Promise.all(extras);
      expect(reg.queueDepth).toBe(0);
    });
  });
});

/**
 * Pre-dispatch admission — the endpoint-side early gate that keeps
 * host-mode traffic from parking unbounded in the `ModelWorkCoordinator`
 * writer queue where `queuedCount` cannot see it. The gate shares this
 * registry's cap: pre-dispatch admits and `withExclusive` waiters draw
 * from the same budget, plus one runner slot while the exec chain is
 * idle (mirroring `withExclusive`'s runner-slot admission).
 */
describe('SessionRegistry.beginPreDispatchAdmission', () => {
  it('idle chain: cap 1 admits runner + one waiter, rejects the next', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

    // Chain idle: one of the admitted callers will take the runner
    // slot, so cap+1 pre-dispatch admissions are legal.
    const permitA = reg.beginPreDispatchAdmission();
    const permitB = reg.beginPreDispatchAdmission();
    let caught: unknown;
    try {
      reg.beginPreDispatchAdmission();
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(QueueFullError);
    expect(caught).toMatchObject({
      queueDepth: 0,
      preDispatchAdmissions: 2,
      admissionFootprint: 2,
      limit: 1,
    });
    permitA.release();
    permitB.release();
  });

  it('busy chain: cap 1 admits exactly one pre-dispatch waiter', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });
    let releaseHolder!: () => void;
    const holderDone = new Promise<void>((r) => {
      releaseHolder = r;
    });
    const holder = reg.withExclusive(async () => {
      await holderDone;
    });
    await Promise.resolve();

    // Runner slot is taken -> only the single waiter slot remains.
    const permitB = reg.beginPreDispatchAdmission();
    expect(() => reg.beginPreDispatchAdmission()).toThrow(QueueFullError);
    // Releasing the pre-dispatch permit frees the slot again.
    permitB.release();
    const permitC = reg.beginPreDispatchAdmission();
    permitC.release();

    releaseHolder();
    await holder;
  });

  it('shares the budget with withExclusive waiters', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 2 });
    let releaseHolder!: () => void;
    const holderDone = new Promise<void>((r) => {
      releaseHolder = r;
    });
    const holder = reg.withExclusive(async () => {
      await holderDone;
    });
    await Promise.resolve();
    const queued = reg.withExclusive(async () => {});
    await Promise.resolve();
    expect(reg.queueDepth).toBe(1);

    // 1 queued waiter + 1 pre-dispatch permit == cap 2 -> next rejects.
    const permit = reg.beginPreDispatchAdmission();
    expect(() => reg.beginPreDispatchAdmission()).toThrow(QueueFullError);
    permit.release();

    releaseHolder();
    await holder;
    await queued;
  });

  it('release is idempotent — double release frees one slot only', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });
    let releaseHolder!: () => void;
    const holderDone = new Promise<void>((r) => {
      releaseHolder = r;
    });
    const holder = reg.withExclusive(async () => {
      await holderDone;
    });
    await Promise.resolve();

    const permitB = reg.beginPreDispatchAdmission();
    permitB.release();
    permitB.release();
    // Were the double release under-counting, TWO admits would now fit
    // under cap 1 with the runner slot taken.
    const permitC = reg.beginPreDispatchAdmission();
    expect(() => reg.beginPreDispatchAdmission()).toThrow(QueueFullError);
    permitC.release();

    releaseHolder();
    await holder;
  });

  it('unbounded registry never rejects pre-dispatch admissions', () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model });
    const permits = [];
    for (let i = 0; i < 64; i += 1) {
      permits.push(reg.beginPreDispatchAdmission());
    }
    for (const permit of permits) permit.release();
    expect(reg.preDispatchAdmitCount).toBe(0);
  });
});

describe('SessionRegistry.withAdmission', () => {
  it('runs up to the configured model capacity and queues the next caller', async () => {
    const reg = new SessionRegistry({
      model: makeMockModel(),
      maxConcurrentDispatches: 2,
      maxQueueDepth: 1,
    });
    const active = new Set<string>();
    const started: string[] = [];
    let release!: () => void;
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const run = (name: string) =>
      reg.withAdmission(async () => {
        active.add(name);
        started.push(name);
        await held;
        active.delete(name);
      });

    const a = run('A');
    const b = run('B');
    const c = run('C');
    await Promise.resolve();
    await Promise.resolve();

    expect(new Set(started)).toEqual(new Set(['A', 'B']));
    expect(active.size).toBe(2);
    expect(reg.queueDepth).toBe(1);
    expect(() => run('D')).toThrow(QueueFullError);
    expect(reg.queueDepth).toBe(1);

    release();
    await Promise.all([a, b, c]);
    expect(started).toEqual(['A', 'B', 'C']);
    expect(active.size).toBe(0);
    expect(reg.queueDepth).toBe(0);
  });

  it('atomically hands pre-dispatch permits into active and queued slots', async () => {
    const reg = new SessionRegistry({
      model: makeMockModel(),
      maxConcurrentDispatches: 2,
      maxQueueDepth: 1,
    });
    const permitA = reg.beginPreDispatchAdmission();
    const permitB = reg.beginPreDispatchAdmission();
    const permitC = reg.beginPreDispatchAdmission();
    expect(() => reg.beginPreDispatchAdmission()).toThrow(QueueFullError);

    let release!: () => void;
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const a = reg.withAdmission(async () => held, permitA);
    const b = reg.withAdmission(async () => held, permitB);
    const c = reg.withAdmission(async () => {}, permitC);
    await Promise.resolve();

    expect(reg.preDispatchAdmitCount).toBe(0);
    expect(reg.queueDepth).toBe(1);
    expect(() => reg.withAdmission(async () => {})).toThrow(QueueFullError);

    release();
    await Promise.all([a, b, c]);
    expect(reg.queueDepth).toBe(0);
    expect(reg.preDispatchAdmitCount).toBe(0);
  });

  it('releases a slot when a concurrent closure rejects', async () => {
    const reg = new SessionRegistry({
      model: makeMockModel(),
      maxConcurrentDispatches: 2,
    });
    const events: string[] = [];
    const failing = reg.withAdmission(async () => {
      events.push('fail');
      throw new Error('boom');
    });
    const peer = reg.withAdmission(async () => {
      events.push('peer');
    });
    const successor = reg.withAdmission(async () => {
      events.push('successor');
    });

    await expect(failing).rejects.toThrow('boom');
    await Promise.all([peer, successor]);
    expect(events).toEqual(['fail', 'peer', 'successor']);
    expect(reg.queueDepth).toBe(0);
  });
});

/**
 * Permit handoff: `withExclusive(fn, permit)` must consume an
 * outstanding permit ATOMICALLY as this call's admission instead of
 * charging `queuedCount` a second time — one budget, one token per
 * request. Without the handoff, a permit-holding request that reaches
 * `withExclusive` would double-spend (its permit still outstanding
 * while it also occupies a waiter slot), and a request whose permit was
 * released early would be counted by neither side while parked in
 * pre-lock async work.
 */
describe('SessionRegistry pre-dispatch permit handoff', () => {
  it('withExclusive consumes a handed-off permit as the waiter charge (no double-spend)', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });
    let releaseHolder!: () => void;
    const holderDone = new Promise<void>((r) => {
      releaseHolder = r;
    });
    const holder = reg.withExclusive(async () => {
      await holderDone;
    });
    await Promise.resolve();

    // The permit occupies the single waiter slot...
    const permit = reg.beginPreDispatchAdmission();
    expect(reg.preDispatchAdmitCount).toBe(1);

    // ...and placement converts it: the SAME budget unit moves from
    // `preDispatchAdmits` to `queuedCount`, with no second cap check
    // (a re-check would double-charge an already-admitted request).
    const queued = reg.withExclusive(async () => {}, permit);
    await Promise.resolve();
    expect(reg.queueDepth).toBe(1);
    expect(reg.preDispatchAdmitCount).toBe(0);

    // Budget is still exactly full: both gates reject the next caller.
    expect(() => reg.beginPreDispatchAdmission()).toThrow(QueueFullError);
    expect(() => reg.withExclusive(async () => {})).toThrow(QueueFullError);

    // Post-handoff release must be a no-op — the token was consumed.
    permit.release();
    expect(reg.queueDepth).toBe(1);
    expect(() => reg.beginPreDispatchAdmission()).toThrow(QueueFullError);

    releaseHolder();
    await holder;
    await queued;
  });

  it('runner-slot handoff retires the permit without charging the queue', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

    // Idle chain: the permit holder becomes the runner; its budget unit
    // is retired, leaving the full waiter budget available.
    const permit = reg.beginPreDispatchAdmission();
    let releaseRunner!: () => void;
    const runnerDone = new Promise<void>((r) => {
      releaseRunner = r;
    });
    const runner = reg.withExclusive(async () => {
      await runnerDone;
    }, permit);
    await Promise.resolve();
    expect(reg.queueDepth).toBe(0);
    expect(reg.preDispatchAdmitCount).toBe(0);

    // Exactly one waiter slot remains under cap 1.
    const next = reg.beginPreDispatchAdmission();
    expect(() => reg.beginPreDispatchAdmission()).toThrow(QueueFullError);
    next.release();

    releaseRunner();
    await runner;
  });

  it('permitless callers cannot double-spend outstanding permits (mixed admission)', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });
    // Active holder occupies the runner slot (outside the budget).
    let releaseHolder!: () => void;
    const holderDone = new Promise<void>((r) => {
      releaseHolder = r;
    });
    const holder = reg.withExclusive(async () => {
      await holderDone;
    });
    await Promise.resolve();

    // The single waiter slot is held as an OUTSTANDING permit — a
    // continuation parked in pre-lock store work, for example.
    const permit = reg.beginPreDispatchAdmission();
    expect(reg.preDispatchAdmitCount).toBe(1);

    // A permitless waiter (the cold-load path calls withExclusive with
    // no permit; a foreign registry's permit degrades to the same) must
    // see the COMBINED footprint and reject — admitting it would put
    // queueDepth + outstanding permits at 2 under cap 1.
    expect(() => reg.withExclusive(async () => {})).toThrow(QueueFullError);
    expect(reg.queueDepth + reg.preDispatchAdmitCount).toBeLessThanOrEqual(1);

    // The permit handoff still lands: its unit converts, total constant.
    const queued = reg.withExclusive(async () => {}, permit);
    await Promise.resolve();
    expect(reg.queueDepth).toBe(1);
    expect(reg.preDispatchAdmitCount).toBe(0);
    expect(reg.queueDepth + reg.preDispatchAdmitCount).toBeLessThanOrEqual(1);

    releaseHolder();
    await holder;
    await queued;
  });

  it('a released (stale) permit falls back to normal waiter charging', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });
    let releaseHolder!: () => void;
    const holderDone = new Promise<void>((r) => {
      releaseHolder = r;
    });
    const holder = reg.withExclusive(async () => {
      await holderDone;
    });
    await Promise.resolve();

    const permit = reg.beginPreDispatchAdmission();
    permit.release();
    expect(reg.preDispatchAdmitCount).toBe(0);

    // The stale permit must NOT skip the cap check or double-free: the
    // call charges `queuedCount` exactly like a permitless caller.
    const queued = reg.withExclusive(async () => {}, permit);
    await Promise.resolve();
    expect(reg.queueDepth).toBe(1);
    expect(() => reg.withExclusive(async () => {})).toThrow(QueueFullError);

    releaseHolder();
    await holder;
    await queued;
  });

  it('idle chain: a permitless runner cannot double-spend the reserved runner entitlement', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

    // Idle chain: the gate legitimately lends the full runner-plus-
    // waiter capacity (cap + 1 = 2) as outstanding permits — exactly
    // ONE of them is entitled to become the runner.
    const permitA = reg.beginPreDispatchAdmission();
    const permitB = reg.beginPreDispatchAdmission();
    expect(reg.preDispatchAdmitCount).toBe(2);
    expect(reg.queueDepth).toBe(0);

    // A permitless call at the still-idle chain would seat itself on
    // the runner entitlement a permit already owns: the footprint (2)
    // fills the whole runner-plus-waiter capacity, so admission must
    // reject — NOT bypass the check because `asWaiter === false`.
    expect(() => reg.withExclusive(async () => {})).toThrow(QueueFullError);
    // The reject path mutated nothing.
    expect(reg.queueDepth).toBe(0);
    expect(reg.preDispatchAdmitCount).toBe(2);

    // Both permits still hand off cleanly. First one becomes the
    // runner: its unit retires and the chain is now occupied.
    let releaseRunner!: () => void;
    const runnerDone = new Promise<void>((r) => {
      releaseRunner = r;
    });
    const runner = reg.withExclusive(async () => {
      await runnerDone;
    }, permitA);
    await Promise.resolve();
    expect(reg.queueDepth).toBe(0);
    expect(reg.preDispatchAdmitCount).toBe(1);
    expect(reg.queueDepth + reg.preDispatchAdmitCount).toBeLessThanOrEqual(1);

    // Second one converts into the single legal waiter slot; the
    // queue depth never exceeds the waiter capacity (cap 1) at any
    // observation point.
    const waiter = reg.withExclusive(async () => {}, permitB);
    await Promise.resolve();
    expect(reg.queueDepth).toBe(1);
    expect(reg.preDispatchAdmitCount).toBe(0);
    expect(reg.queueDepth).toBeLessThanOrEqual(1);

    releaseRunner();
    await runner;
    await waiter;
    expect(reg.queueDepth).toBe(0);
    expect(reg.preDispatchAdmitCount).toBe(0);
  });

  it('idle chain: a permitless runner IS admitted while the entitlement is free (no over-reject)', async () => {
    // Over-rejection guard for the unified admission check: with only
    // ONE outstanding permit under cap 1, the runner entitlement is
    // still free (footprint 1 < cap 1 + entitlement 1) — a permitless
    // arrival at the idle chain must run immediately, and the parked
    // permit must still convert into the waiter slot behind it.
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxQueueDepth: 1 });

    const permit = reg.beginPreDispatchAdmission();
    let releaseRunner!: () => void;
    const runnerDone = new Promise<void>((r) => {
      releaseRunner = r;
    });
    const runner = reg.withExclusive(async () => {
      await runnerDone;
    });
    await Promise.resolve();
    expect(reg.queueDepth).toBe(0);
    expect(reg.preDispatchAdmitCount).toBe(1);

    const waiter = reg.withExclusive(async () => {}, permit);
    await Promise.resolve();
    expect(reg.queueDepth).toBe(1);
    expect(reg.preDispatchAdmitCount).toBe(0);

    releaseRunner();
    await runner;
    await waiter;
    expect(reg.queueDepth).toBe(0);
  });
});

describe('SessionRegistry idle probe', () => {
  function deferred(): { promise: Promise<void>; resolve: () => void } {
    let resolve!: () => void;
    const promise = new Promise<void>((r) => {
      resolve = r;
    });
    return { promise, resolve };
  }

  async function settle(): Promise<void> {
    for (let i = 0; i < 10; i++) await Promise.resolve();
  }

  for (const lane of ['withAdmission', 'withExclusive'] as const) {
    it(`a dispatch entering ${lane} during an idle probe runs only after the probe settles`, async () => {
      const reg = new SessionRegistry({
        model: makeMockModel(),
        maxConcurrentDispatches: lane === 'withAdmission' ? 2 : 1,
      });
      const probe = deferred();
      expect(reg.tryIdleProbe(() => probe.promise)).not.toBeNull();
      expect(reg.tryIdleProbe(() => Promise.resolve())).toBeNull();

      const ran: string[] = [];
      const dispatch = reg[lane](async () => {
        ran.push('dispatch');
      });
      expect(reg.activeDispatches).toBe(1);
      await settle();
      expect(ran).toEqual([]);

      probe.resolve();
      await dispatch;
      expect(ran).toEqual(['dispatch']);
    });

    it(`refuses an idle probe while ${lane} holds a dispatch`, async () => {
      const reg = new SessionRegistry({
        model: makeMockModel(),
        maxConcurrentDispatches: lane === 'withAdmission' ? 2 : 1,
      });
      const hold = deferred();
      const dispatch = reg[lane](() => hold.promise);
      const call = vi.fn(() => Promise.resolve());
      expect(reg.tryIdleProbe(call)).toBeNull();
      expect(call).not.toHaveBeenCalled();
      hold.resolve();
      await dispatch;
      expect(reg.tryIdleProbe(call)).not.toBeNull();
      expect(call).toHaveBeenCalledTimes(1);
    });
  }

  it('releases held dispatches when the probe rejects', async () => {
    const reg = new SessionRegistry({ model: makeMockModel(), maxConcurrentDispatches: 2 });
    const request = reg.tryIdleProbe(() => Promise.reject(new Error('model exited')));
    expect(request).not.toBeNull();
    await expect(request).rejects.toThrow('model exited');
    await expect(reg.withAdmission(async () => 'ran')).resolves.toBe('ran');
  });
});

describe('SessionRegistry multi-warm capacity (maxConcurrentDispatches > 1)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-01-01T00:00:00Z'));
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('retains up to maxConcurrentDispatches warm sessions without evicting peers on lookup or adopt', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxConcurrentDispatches: 3 });
    const s1 = new ChatSession(model);
    const s2 = new ChatSession(model);
    const s3 = new ChatSession(model);
    await s1.send('seed-1', { config: { cacheOwnerId: 'owner-1' } });
    await s2.send('seed-2', { config: { cacheOwnerId: 'owner-2' } });
    await s3.send('seed-3', { config: { cacheOwnerId: 'owner-3' } });

    expect(reg.adopt('resp_1', s1, 'sys-1')).toBe(false);
    expect(reg.adopt('resp_2', s2, 'sys-2')).toBe(false);
    expect(reg.adopt('resp_3', s3, 'sys-3')).toBe(false);
    expect(reg.size).toBe(3);
    expect(releaseOwnerSpy(model)).not.toHaveBeenCalled();

    // Missing lookup leaves all 3 peer warm slots intact and schedules no disposal.
    const miss = reg.getOrCreate('resp_unknown', null);
    expect(miss.hit).toBe(false);
    expect(miss.evicted).toBeUndefined();
    expect(reg.size).toBe(3);
    expect(releaseOwnerSpy(model)).not.toHaveBeenCalled();

    // Leasing resp_2 leaves resp_1 and resp_3 intact.
    const hit2 = reg.getOrCreate('resp_2', 'sys-2');
    expect(hit2.hit).toBe(true);
    expect(hit2.session).toBe(s2);
    expect(hit2.evicted).toBeUndefined();
    expect(reg.size).toBe(2);

    // Re-adopting resp_2b brings size back to 3 with zero eviction.
    expect(reg.adopt('resp_2b', s2, 'sys-2')).toBe(false);
    expect(reg.size).toBe(3);
    expect(releaseOwnerSpy(model)).not.toHaveBeenCalled();

    // Adopting a 4th session evicts only the oldest entry (resp_1) and schedules its disposal.
    const s4 = new ChatSession(model);
    await s4.send('seed-4', { config: { cacheOwnerId: 'owner-4' } });
    expect(reg.adopt('resp_4', s4, 'sys-4')).toBe(true);
    expect(reg.size).toBe(3);
    await reg.flushPendingDisposals();
    expect(releaseOwnerSpy(model).mock.calls.map(([ownerId]) => ownerId)).toEqual(['owner-1']);

    // resp_3, resp_2b, and resp_4 all remain warm and leasable.
    expect(reg.getOrCreate('resp_3', 'sys-3').session).toBe(s3);
    expect(reg.getOrCreate('resp_2b', 'sys-2').session).toBe(s2);
    expect(reg.getOrCreate('resp_4', 'sys-4').session).toBe(s4);
    expect(reg.size).toBe(0);
  });

  it('evicts only the mismatched entry on instructions/salt drift without disturbing peers', async () => {
    const model = makeMockModel();
    const reg = new SessionRegistry({ model, maxConcurrentDispatches: 2 });
    const s1 = new ChatSession(model);
    const s2 = new ChatSession(model);
    await s1.send('seed-1', { config: { cacheOwnerId: 'owner-1' } });
    await s2.send('seed-2', { config: { cacheOwnerId: 'owner-2' } });

    reg.adopt('resp_1', s1, 'sys-a', null, 'salt-a');
    reg.adopt('resp_2', s2, 'sys-b', null, 'salt-b');

    const mismatch = reg.getOrCreate('resp_1', 'sys-changed', null, 'salt-a');
    expect(mismatch.hit).toBe(false);
    expect(mismatch.evicted).toBe(true);
    expect(reg.size).toBe(1);
    await reg.flushPendingDisposals();
    expect(releaseOwnerSpy(model).mock.calls.map(([ownerId]) => ownerId)).toEqual(['owner-1']);

    const peer = reg.getOrCreate('resp_2', 'sys-b', null, 'salt-b');
    expect(peer.hit).toBe(true);
    expect(peer.session).toBe(s2);
  });
});

describe('SessionRegistry failed disposal retries and sweep', () => {
  it('sweep() retries failed disposals without disturbing live warm entries or double-disposing in-flight retries', async () => {
    let resolveRetry!: () => void;
    let calls = 0;
    const model = makeMockModel();
    const releaseCacheOwner = releaseOwnerSpy(model);
    releaseCacheOwner.mockImplementation((ownerId: string) => {
      if (ownerId !== 'failed-owner') return Promise.resolve(undefined);
      calls += 1;
      if (calls === 1) return Promise.reject(new Error('transient release failure'));
      return new Promise<void>((resolve) => {
        resolveRetry = resolve;
      });
    });

    const reg = new SessionRegistry({ model, maxConcurrentDispatches: 2, ttlSec: 60 });
    const live = new ChatSession(model);
    await live.send('seed-live', { config: { cacheOwnerId: 'live-owner' } });
    reg.adopt('resp_live', live, 'sys');

    const failed = new ChatSession(model);
    await failed.send('seed-failed', { config: { cacheOwnerId: 'failed-owner' } });
    await expect(reg.disposeSession(failed)).rejects.toThrow('transient release failure');
    expect(reg.hasFailedDisposals).toBe(true);
    expect(reg.pendingDisposalCount).toBe(1);

    // First sweep schedules one non-blocking retry; second overlapping sweep
    // and retryFailedDisposals() must NOT double-dispose while in flight.
    reg.sweep();
    expect(calls).toBe(2);
    expect(reg.hasFailedDisposals).toBe(false);
    expect(reg.pendingDisposalCount).toBe(1);
    expect(reg.size).toBe(1);

    reg.sweep();
    await reg.retryFailedDisposals();
    expect(calls).toBe(2);

    // Teardown flush awaits the in-flight retry started by sweep().
    let flushed = false;
    const flushPromise = reg.flushPendingDisposals().then(() => {
      flushed = true;
    });
    await Promise.resolve();
    await Promise.resolve();
    expect(flushed).toBe(false);

    resolveRetry();
    await flushPromise;
    expect(flushed).toBe(true);
    expect(reg.hasFailedDisposals).toBe(false);
    expect(reg.pendingDisposalCount).toBe(0);
    expect(reg.size).toBe(1);
    expect(reg.getOrCreate('resp_live', 'sys').session).toBe(live);
  });

  it('retryFailedDisposals() retries only failedDisposals without blocking on unrelated pendingDisposals and stays bounded on persistent failure', async () => {
    let releaseBlockedEviction!: () => void;
    const blockedEviction = new Promise<void>((resolve) => {
      releaseBlockedEviction = resolve;
    });
    let failedAttempts = 0;
    const model = makeMockModel();
    const releaseCacheOwner = releaseOwnerSpy(model);
    releaseCacheOwner.mockImplementation((ownerId: string) => {
      if (ownerId === 'blocked-eviction') return blockedEviction;
      if (ownerId === 'flaky-owner') {
        failedAttempts += 1;
        if (failedAttempts <= 2) return Promise.reject(new Error(`flaky failure #${failedAttempts}`));
      }
      return Promise.resolve(undefined);
    });

    const reg = new SessionRegistry({ model, maxConcurrentDispatches: 2 });
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      // Seed an unrelated slow eviction in pendingDisposals.
      const evicted = new ChatSession(model);
      await evicted.send('seed-evicted', { config: { cacheOwnerId: 'blocked-eviction' } });
      reg.adopt('resp_evict', evicted, null);
      reg.drop('resp_evict');
      expect(reg.pendingDisposalCount).toBe(1);

      // Fail a separate direct disposal so it enters failedDisposals.
      const flaky = new ChatSession(model);
      await flaky.send('seed-flaky', { config: { cacheOwnerId: 'flaky-owner' } });
      await expect(reg.disposeSession(flaky)).rejects.toThrow('flaky failure #1');
      expect(reg.hasFailedDisposals).toBe(true);
      expect(reg.pendingDisposalCount).toBe(2);

      // First retryFailedDisposals(): tries flaky once (attempt #2 fails), returns
      // boundedly WITHOUT waiting on blockedEviction.
      await reg.retryFailedDisposals();
      expect(failedAttempts).toBe(2);
      expect(reg.hasFailedDisposals).toBe(true);
      expect(reg.pendingDisposalCount).toBe(2);

      // Second retryFailedDisposals(): attempt #3 succeeds, clearing failedDisposals
      // while blockedEviction is still pending.
      await reg.retryFailedDisposals();
      expect(failedAttempts).toBe(3);
      expect(reg.hasFailedDisposals).toBe(false);
      expect(reg.pendingDisposalCount).toBe(1);
    } finally {
      releaseBlockedEviction();
      await reg.flushPendingDisposals();
      consoleError.mockRestore();
    }

    expect(reg.pendingDisposalCount).toBe(0);
  });

  it('concurrent disposeSession() and retryFailedDisposals() deduplicate without calling ChatSession.dispose() twice in flight', async () => {
    let resolveSecondAttempt!: () => void;
    let attempts = 0;
    const model = makeMockModel();
    const releaseCacheOwner = releaseOwnerSpy(model);
    releaseCacheOwner.mockImplementation(() => {
      attempts += 1;
      if (attempts === 1) return Promise.reject(new Error('first fail'));
      return new Promise<void>((resolve) => {
        resolveSecondAttempt = resolve;
      });
    });

    const reg = new SessionRegistry({ model, maxConcurrentDispatches: 2 });
    const session = new ChatSession(model);
    await session.send('seed', { config: { cacheOwnerId: 'dedup-owner' } });
    await expect(reg.disposeSession(session)).rejects.toThrow('first fail');

    const retryPromise = reg.retryFailedDisposals();
    const directDisposePromise = reg.disposeSession(session);
    const secondRetryPromise = reg.retryFailedDisposals();

    expect(attempts).toBe(2);
    resolveSecondAttempt();
    await Promise.all([retryPromise, directDisposePromise, secondRetryPromise]);

    expect(attempts).toBe(2);
    expect(reg.hasFailedDisposals).toBe(false);
    expect(reg.pendingDisposalCount).toBe(0);
  });
});
