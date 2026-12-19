import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  ModelLoadCancelledError,
  ModelWorkCoordinator,
  type ModelUse,
} from '../../packages/server/src/model-work-coordinator.js';

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

const tick = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

function withDeadline<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Timed out after ${ms}ms waiting for ${label}`)), ms);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      },
    );
  });
}

describe('ModelWorkCoordinator', () => {
  it('lets inference readers overlap', async () => {
    const coordinator = new ModelWorkCoordinator();
    const release = deferred();
    const events: string[] = [];

    const a = coordinator.withInference(async () => {
      events.push('a:start');
      await release.promise;
      events.push('a:end');
    });
    const b = coordinator.withInference(async () => {
      events.push('b:start');
      await release.promise;
      events.push('b:end');
    });

    await tick();
    expect(events).toEqual(['a:start', 'b:start']);

    release.resolve();
    await Promise.all([a, b]);
    expect(events).toEqual(['a:start', 'b:start', 'a:end', 'b:end']);
  });

  it('flags the first writer as load_owner=true and a follower as load_owner=false', async () => {
    // Observability split: request A drives a cold load while request B
    // arrives microseconds later. Without the split, B's `resolve_ms`
    // looks like the full load latency even though A actually paid the
    // cost. `withModelLoadInstrumented` returns `owner=true` only when
    // the lock was free at sync-time; the follower observes `owner=false`
    // because A's `acquireWrite` already incremented `waitingWriters`.
    const coordinator = new ModelWorkCoordinator();
    const releaseA = deferred();
    const order: string[] = [];

    const aPromise = coordinator.withModelLoadInstrumented(async () => {
      order.push('a:start');
      await releaseA.promise;
      order.push('a:end');
      return 'A';
    });

    // Let A acquire the writer slot before B arrives. After this tick,
    // A is parked inside `fn` (awaiting `releaseA.promise`); the writer
    // lock is held synchronously so B will observe contention.
    await tick();

    const bPromise = coordinator.withModelLoadInstrumented(async () => {
      order.push('b:start');
      return 'B';
    });

    await tick();
    expect(order).toEqual(['a:start']);

    releaseA.resolve();
    const [a, b] = await Promise.all([aPromise, bPromise]);

    expect(a.owner).toBe(true);
    expect(a.result).toBe('A');
    expect(b.owner).toBe(false);
    expect(b.result).toBe('B');
    expect(order).toEqual(['a:start', 'a:end', 'b:start']);
  });

  it('partitions wait vs own-execution time in the instrumented outcome', async () => {
    // Regression: `serverLoadWaitMs` and `serverModelResolveMs` used to
    // both subtract from the same end timestamp, so a follower request
    // saw both fields report the full cold-load duration. The
    // coordinator now measures the two phases internally and exposes
    // them as `waitMs` (time blocked in `acquireWrite`) and `ownMs`
    // (time inside `fn` with the writer lock held). Together they
    // partition the call without overlap.
    const coordinator = new ModelWorkCoordinator();
    const aStarted = deferred();
    const releaseA = deferred();
    const OWN_DURATION_MS = 50;

    const aPromise = coordinator.withModelLoadInstrumented(async () => {
      aStarted.resolve();
      // Sleep inside the writer-held region so A's `ownMs` measures
      // the load-like work and B's `waitMs` measures the same span
      // from the other side of the lock.
      await new Promise<void>((resolve) => setTimeout(resolve, OWN_DURATION_MS));
      await releaseA.promise;
      return 'A';
    });

    // Wait until A has the writer slot and is parked inside `fn`.
    // Otherwise B might arrive before A's synchronous `acquireWrite`
    // increments `waitingWriters`, and the owner check would mis-fire.
    await aStarted.promise;

    const bPromise = coordinator.withModelLoadInstrumented(async () => 'B');

    releaseA.resolve();
    const [a, b] = await Promise.all([aPromise, bPromise]);

    expect(a.owner).toBe(true);
    expect(a.waitMs).toBeLessThan(20);
    expect(a.ownMs).toBeGreaterThanOrEqual(OWN_DURATION_MS - 5);

    expect(b.owner).toBe(false);
    expect(b.waitMs).toBeGreaterThanOrEqual(OWN_DURATION_MS - 5);
    expect(b.ownMs).toBeLessThan(20);
  });

  it('flags load_owner=true when a writer arrives during active inference reads', async () => {
    // Regression: the owner-decision predicate used to AND in
    // `activeReaders === 0`, so a writer that arrived during a live
    // inference read was mislabeled as `owner=false` and its
    // own load latency landed in `load_wait_ms` instead of
    // `resolve_ms`. The contract per `ModelLoadOutcome` and the
    // surrounding doc-comment is: a caller owns the load iff no
    // other writer is active and no writer is queued ahead — active
    // readers MUST NOT demote the arriving writer because, once
    // those reads drain, this writer is the one that performs the
    // load.
    const coordinator = new ModelWorkCoordinator();
    const readerRelease = deferred();
    const READER_HOLD_MS = 40;

    const readerPromise = coordinator.withInference(() => readerRelease.promise);

    // Let the reader synchronously increment `activeReaders` before
    // the writer arrives, so the bug branch (the `activeReaders === 0`
    // term) would fire if reintroduced.
    await tick();

    const writerPromise = coordinator.withModelLoadInstrumented(async () => 'W');

    // The hold starts after the writer queued, so a slow machine only makes its `waitMs` longer.
    setTimeout(() => readerRelease.resolve(), READER_HOLD_MS);
    const [, w] = await Promise.all([readerPromise, writerPromise]);

    expect(w.owner).toBe(true);
    expect(w.result).toBe('W');
    expect(w.waitMs).toBeGreaterThanOrEqual(READER_HOLD_MS - 5);
  });

  it('gives pending model loads priority over new inference readers', async () => {
    const coordinator = new ModelWorkCoordinator();
    const releaseRead = deferred();
    const releaseWrite = deferred();
    const events: string[] = [];

    const read1 = coordinator.withInference(async () => {
      events.push('read1:start');
      await releaseRead.promise;
      events.push('read1:end');
    });
    await tick();

    const write = coordinator.withModelLoad(async () => {
      events.push('write:start');
      await releaseWrite.promise;
      events.push('write:end');
    });
    const read2 = coordinator.withInference(async () => {
      events.push('read2:start');
    });

    await tick();
    expect(events).toEqual(['read1:start']);

    releaseRead.resolve();
    await tick();
    expect(events).toEqual(['read1:start', 'read1:end', 'write:start']);

    releaseWrite.resolve();
    await Promise.all([read1, write, read2]);
    expect(events).toEqual(['read1:start', 'read1:end', 'write:start', 'write:end', 'read2:start']);
  });

  it('wakes parked readers immediately when the only queued writer aborts behind an active reader', async () => {
    const coordinator = new ModelWorkCoordinator();
    const releaseRead1 = deferred();
    const events: string[] = [];

    const read1 = coordinator.withInference(async () => {
      events.push('read1:start');
      await releaseRead1.promise;
      events.push('read1:end');
    });
    try {
      await tick();

      const abortWriter = new AbortController();
      const write = coordinator.withModelLoad(
        async () => {
          events.push('write:start');
        },
        'aborted-model',
        abortWriter.signal,
      );
      const read2 = coordinator.withInference(async () => {
        events.push('read2:start');
      });

      await tick();
      expect(coordinator.waitingWriters).toBe(1);
      expect(events).toEqual(['read1:start']);

      abortWriter.abort();
      await withDeadline(expect(write).rejects.toThrow(), 2_000, 'aborted writer rejection');
      await withDeadline(read2, 2_000, 'parked reader wake-up');

      // read2 must have run while read1 is still active.
      expect(coordinator.waitingWriters).toBe(0);
      expect(coordinator.readerCount).toBe(1);
      expect(coordinator.lastLoad).toBeNull();
      expect(events).toEqual(['read1:start', 'read2:start']);
    } finally {
      releaseRead1.resolve();
      await withDeadline(read1, 2_000, 'read1 completion');
    }
    expect(events).toEqual(['read1:start', 'read2:start', 'read1:end']);
  });

  it('keeps parked readers waiting until every queued writer ahead of them aborts or completes', async () => {
    const coordinator = new ModelWorkCoordinator();
    const releaseRead1 = deferred();
    const events: string[] = [];

    const read1 = coordinator.withInference(async () => {
      events.push('read1:start');
      await releaseRead1.promise;
      events.push('read1:end');
    });
    try {
      await tick();

      const abortW1 = new AbortController();
      const abortW2 = new AbortController();
      const w1 = coordinator.withModelLoad(
        async () => {
          events.push('w1:start');
        },
        'm1',
        abortW1.signal,
      );
      const w2 = coordinator.withModelLoad(
        async () => {
          events.push('w2:start');
        },
        'm2',
        abortW2.signal,
      );
      const read2 = coordinator.withInference(async () => {
        events.push('read2:start');
      });

      await tick();
      expect(coordinator.waitingWriters).toBe(2);
      expect(events).toEqual(['read1:start']);

      abortW1.abort();
      await withDeadline(expect(w1).rejects.toThrow(), 2_000, 'w1 abort');
      await tick();
      // w2 is still queued, so writer-preference fairness keeps read2 parked.
      expect(coordinator.waitingWriters).toBe(1);
      expect(events).toEqual(['read1:start']);

      abortW2.abort();
      await withDeadline(expect(w2).rejects.toThrow(), 2_000, 'w2 abort');
      await withDeadline(read2, 2_000, 'read2 wake-up after w2 abort');
      expect(coordinator.waitingWriters).toBe(0);
      expect(events).toEqual(['read1:start', 'read2:start']);
    } finally {
      releaseRead1.resolve();
      await withDeadline(read1, 2_000, 'read1 completion');
    }
  });

  it('rejects a parked reader sharing the aborted signal with the last queued writer while waking live readers', async () => {
    const coordinator = new ModelWorkCoordinator();
    const releaseRead1 = deferred();
    const releaseLiveRead = deferred();
    const events: string[] = [];

    const read1 = coordinator.withInference(async () => {
      events.push('read1:start');
      await releaseRead1.promise;
      events.push('read1:end');
    });
    let liveReader: Promise<void> | undefined;
    try {
      await tick();

      const sharedAbort = new AbortController();
      const writer = coordinator.withModelLoad(
        async () => {
          events.push('writer:start');
        },
        'm1',
        sharedAbort.signal,
      );
      const cancelledReader = coordinator.withInference(async () => {
        events.push('cancelledReader:start');
      }, sharedAbort.signal);
      liveReader = coordinator.withInference(async () => {
        events.push('liveReader:start');
        await releaseLiveRead.promise;
        events.push('liveReader:end');
      });

      await tick();
      expect(coordinator.waitingWriters).toBe(1);
      expect(events).toEqual(['read1:start']);

      sharedAbort.abort();
      await withDeadline(expect(writer).rejects.toThrow(), 2_000, 'shared writer abort');
      await withDeadline(expect(cancelledReader).rejects.toThrow(), 2_000, 'shared reader abort');
      await tick();

      // Only liveReader woke; cancelledReader never ran and did not inflate readerCount.
      expect(coordinator.waitingWriters).toBe(0);
      expect(coordinator.readerCount).toBe(2);
      expect(events).toEqual(['read1:start', 'liveReader:start']);
    } finally {
      releaseLiveRead.resolve();
      releaseRead1.resolve();
      const pending = liveReader ? [liveReader, read1] : [read1];
      await withDeadline(Promise.allSettled(pending), 2_000, 'reader cleanup').catch(() => {});
    }
    expect(coordinator.readerCount).toBe(0);
    expect(events).toEqual(['read1:start', 'liveReader:start', 'liveReader:end', 'read1:end']);
  });

  it('aborts without running fn or writing lastLoad when signal aborts after writer handoff before microtask resumes', async () => {
    for (const instrumented of [false, true]) {
      const coordinator = new ModelWorkCoordinator();
      const releaseFirst = deferred();
      const abortSecond = new AbortController();
      const events: string[] = [];
      let sawGrantedBeforeAbort = false;

      const first = coordinator.withModelLoad(async () => {
        events.push('first:start');
        await releaseFirst.promise;
        events.push('first:end');
        // Queue a 2-hop microtask: hop 1 runs just before `withModelLoad`'s
        // `finally -> releaseWrite() -> drain()` grants `second`, so hop 2
        // lands strictly AFTER `grant()` removed `onAbort` and BEFORE
        // `second`'s `await acquireWrite(signal)` continuation resumes.
        queueMicrotask(() => {
          queueMicrotask(() => {
            sawGrantedBeforeAbort = coordinator.writerActive && coordinator.waitingWriters === 1;
            abortSecond.abort();
          });
        });
      }, 'first-model');
      try {
        await tick();

        const second = instrumented
          ? coordinator.withModelLoadInstrumented(
              async () => {
                events.push('second:start');
              },
              'second-model',
              abortSecond.signal,
            )
          : coordinator.withModelLoad(
              async () => {
                events.push('second:start');
              },
              'second-model',
              abortSecond.signal,
            );
        let lastLoadWhenThirdStarted: ModelWorkCoordinator['lastLoad'] = null;
        const third = coordinator.withModelLoad(async () => {
          lastLoadWhenThirdStarted = coordinator.lastLoad;
          events.push('third:start');
        }, 'third-model');
        await tick();

        releaseFirst.resolve();

        await withDeadline(expect(second).rejects.toThrow(), 2_000, 'post-handoff second abort');
        await withDeadline(Promise.all([first, third]), 2_000, 'first and third writers');

        expect(sawGrantedBeforeAbort).toBe(true);
        expect(lastLoadWhenThirdStarted).toMatchObject({ label: 'first-model', ok: true, error: null });
        expect(events).toEqual(['first:start', 'first:end', 'third:start']);
        expect(coordinator.writerActive).toBe(false);
        expect(coordinator.waitingWriters).toBe(0);
        expect(coordinator.lastLoad).toMatchObject({ label: 'third-model', ok: true });
      } finally {
        releaseFirst.resolve();
        await withDeadline(first, 2_000, 'first writer cleanup');
      }
    }
  });

  it('aborts withInference without running fn if signal aborts after reader grant before microtask resumes', async () => {
    const coordinator = new ModelWorkCoordinator();
    const releaseWrite = deferred();
    const abortRead = new AbortController();
    const events: string[] = [];
    let sawReaderGrantedBeforeAbort = false;

    const write = coordinator.withModelLoad(async () => {
      events.push('write:start');
      await releaseWrite.promise;
      events.push('write:end');
      queueMicrotask(() => {
        queueMicrotask(() => {
          sawReaderGrantedBeforeAbort = coordinator.readerCount === 1;
          abortRead.abort();
        });
      });
    }, 'm1');
    try {
      await tick();

      const cancelledRead = coordinator.withInference(async () => {
        events.push('cancelledRead:start');
      }, abortRead.signal);
      await tick();

      releaseWrite.resolve();

      await withDeadline(expect(cancelledRead).rejects.toThrow(), 2_000, 'post-grant reader abort');
      await withDeadline(write, 2_000, 'write completion');

      expect(sawReaderGrantedBeforeAbort).toBe(true);
      expect(events).toEqual(['write:start', 'write:end']);
      expect(coordinator.readerCount).toBe(0);
    } finally {
      releaseWrite.resolve();
      await withDeadline(write, 2_000, 'write cleanup');
    }
  });
});

describe('ModelWorkCoordinator.acquireModelUse', () => {
  const KEEP_MS = 2_000;
  afterEach(() => {
    vi.useRealTimers();
  });

  /** One model in memory at a time; `use` asks for a model by name. */
  function single(resident: string | null = null) {
    const coordinator = new ModelWorkCoordinator();
    const host = { coordinator, resident, loads: [] as string[], granted: [] as string[] };
    const use = async (name: string, signal?: AbortSignal, load?: () => Promise<void> | void): Promise<ModelUse> => {
      const held = await coordinator.acquireModelUse({
        ready: () => host.resident === name,
        load: async () => {
          host.loads.push(name);
          await load?.();
          host.resident = name;
        },
        label: name,
        signal,
      });
      host.granted.push(name);
      return held;
    };
    return Object.assign(host, { use });
  }
  const flush = async (): Promise<void> => {
    for (let i = 0; i < 20; i += 1) await Promise.resolve();
  };

  it('takes the slot of a ready model in the same tick, beside other uses, and records no load', async () => {
    const host = single('a');
    const first = host.use('a');
    expect(host.coordinator.readerCount).toBe(1);
    const second = await host.use('a');
    expect(second).toMatchObject({ immediate: true, owner: false, waitMs: 0, ownMs: 0 });
    expect(host.coordinator.readerCount).toBe(2);
    expect(host.coordinator.lastLoad).toBeNull();
    expect(host.loads).toEqual([]);
    (await first).release();
    second.release();
    expect(host.coordinator.readerCount).toBe(0);
  });

  it('turns the exclusive slot of a load into a reader slot before a waiting load can take it', async () => {
    const host = single();
    const gate = deferred();
    const loading = host.use('a', undefined, () => gate.promise);
    expect(host.coordinator.writerActive).toBe(true);
    let next = false;
    const other = host.coordinator.withModelLoad(() => {
      next = true;
    });
    expect(host.coordinator.waitingWriters).toBe(1);
    gate.resolve();
    const use = await loading;
    await flush();
    expect(next).toBe(false);
    expect(host.coordinator.writerActive).toBe(false);
    expect(host.coordinator.readerCount).toBe(1);
    use.release();
    await other;
    expect(next).toBe(true);
  });

  it('splits own and peer load time, and a use that loaded nothing leaves the load record alone', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    const host = single();
    const gate = deferred();
    const first = host.use('a', undefined, () => gate.promise);
    const second = host.use('a');
    expect(host.coordinator.waitingWriters).toBe(1);
    await flush();
    vi.setSystemTime(Date.now() + 700);
    gate.resolve();
    const [owner, follower] = await Promise.all([first, second]);
    expect(owner).toMatchObject({ immediate: false, owner: true, waitMs: 0, ownMs: 700 });
    expect(follower).toMatchObject({ immediate: false, owner: false, waitMs: 700, ownMs: 0 });
    expect(host.loads).toEqual(['a']);
    const record = host.coordinator.lastLoad;
    expect(record).toMatchObject({ label: 'a', ok: true, error: null });

    owner.release();
    follower.release();
    (await host.use('a')).release();
    expect(host.coordinator.lastLoad).toBe(record);
  });

  it('grants every waiting use of a model at once, and a later arrival waits behind the queue', async () => {
    const host = single('a');
    const running = await host.use('a');
    const b1 = host.use('b');
    const a1 = host.use('a');
    const b2 = host.use('b');
    expect(host.coordinator.waitingWriters).toBe(3);
    running.release();
    const uses = await Promise.all([b1, b2]);
    const a2 = host.use('a');
    const b3 = host.use('b');
    await flush();
    // `b` is loaded, yet its third use came after a waiting `a`.
    expect(host.granted).toEqual(['a', 'b', 'b']);
    for (const use of uses) use.release();
    for (const use of await Promise.all([a1, a2])) use.release();
    (await b3).release();
    expect(host.loads).toEqual(['b', 'a', 'b']);
  });

  it('frees a place in the queue on abort, also between the grant and the resume', async () => {
    const host = single('a');
    let running = await host.use('a');
    const waiting = new AbortController();
    const queued = host.use('b', waiting.signal);
    const behind = host.use('a');
    waiting.abort();
    await expect(queued).rejects.toThrow();
    (await behind).release();

    for (const slot of ['reader slot', 'exclusive slot']) {
      const client = new AbortController();
      const granted = host.use('b', client.signal);
      const after = host.use('a');
      if (slot === 'reader slot') host.resident = 'b';
      running.release();
      expect(host.coordinator.writerActive).toBe(slot === 'exclusive slot');
      host.resident = 'a';
      client.abort();
      await expect(granted).rejects.toThrow();
      running = await after;
      expect(host.coordinator.readerCount).toBe(1);
      expect(host.coordinator.writerActive).toBe(false);
    }
    expect(host.loads).toEqual([]);
  });

  it('gives the slot back after a failed or cancelled load, and records only the failed one', async () => {
    const host = single();
    const failed = host.use('a', undefined, () => {
      throw new Error('no weights');
    });
    const next = host.use('b');
    await expect(failed).rejects.toThrow('no weights');
    (await next).release();
    expect(host.loads).toEqual(['a', 'b']);
    const record = host.coordinator.lastLoad;
    expect(record).toMatchObject({ label: 'b', ok: true });

    const cancelled = host.use('a', undefined, () => {
      throw new ModelLoadCancelledError();
    });
    await expect(cancelled).rejects.toThrow(ModelLoadCancelledError);
    expect(host.coordinator.lastLoad).toBe(record);
    expect(host.coordinator.writerActive).toBe(false);

    await expect(
      host.use('a', undefined, () => {
        throw new Error('still none');
      }),
    ).rejects.toThrow('still none');
    expect(host.coordinator.lastLoad).toMatchObject({ label: 'a', ok: false, error: 'still none' });
  });

  it('lets a waiting request whose `ready` throws run its own load, and goes on with the others', async () => {
    const host = single();
    const gate = deferred();
    const loading = host.use('a', undefined, () => gate.promise);
    let threw = 0;
    const broken = host.coordinator.acquireModelUse({
      ready: () => {
        threw += 1;
        throw new Error('bind failed');
      },
      load: () => {
        throw new Error('load failed');
      },
    });
    const peer = host.use('b');
    gate.resolve();
    const first = await loading;
    expect(threw).toBeGreaterThan(0);
    first.release();
    await expect(broken).rejects.toThrow('load failed');
    (await peer).release();
    expect(host.loads).toEqual(['a', 'b']);
    expect(host.coordinator.readerCount).toBe(0);
    expect(host.coordinator.waitingWriters).toBe(0);
    expect(host.coordinator.writerActive).toBe(false);
  });

  it('releases once', async () => {
    const host = single('a');
    const first = await host.use('a');
    const second = await host.use('a');
    first.release();
    first.release();
    expect(host.coordinator.readerCount).toBe(1);
    second.release();
    expect(host.coordinator.readerCount).toBe(0);
  });

  it('keeps a model past a token count without holding the process, and wakes nobody when nobody waits', async () => {
    const timers = vi.spyOn(globalThis, 'setTimeout');
    try {
      const host = single('a');
      (await host.use('a')).release({ keepModel: true });
      const timer = timers.mock.results.at(-1)!.value as NodeJS.Timeout;
      expect(timers.mock.calls.at(-1)![1]).toBe(KEEP_MS);
      expect(timer.hasRef()).toBe(false);
      clearTimeout(timer);
    } finally {
      timers.mockRestore();
    }
  });

  it('counts the keep from the first token count, also when nobody waits yet', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const host = single('a');
    (await host.use('a')).release({ keepModel: true });
    vi.advanceTimersByTime(KEEP_MS - 1);
    (await host.use('a')).release({ keepModel: true });
    const other = host.use('b');
    await flush();
    expect(host.loads).toEqual([]);
    vi.advanceTimersByTime(1);
    (await other).release();
    expect(host.loads).toEqual(['b']);
  });

  it('starts no second keep for a use that passed a waiting request', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const host = single('a');
    (await host.use('a')).release({ keepModel: true });
    const other = host.use('b');
    const passed = await host.use('a');
    expect(passed.immediate).toBe(true);
    vi.advanceTimersByTime(KEEP_MS);
    await flush();
    expect(host.loads).toEqual([]);
    passed.release({ keepModel: true });
    (await other).release();
    expect(host.loads).toEqual(['b']);
  });

  it.each(['withModelLoad', 'withWeightRelease'] as const)(
    '%s ends the keep and runs before the requests it held back',
    async (explicit) => {
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
      const host = single('a');
      (await host.use('a')).release({ keepModel: true });
      const other = host.use('b');
      await flush();
      expect(host.loads).toEqual([]);
      await host.coordinator[explicit](() => {
        host.resident = null;
        expect(host.loads).toEqual([]);
      });
      (await other).release();
      expect(host.loads).toEqual(['b']);
      expect(vi.getTimerCount()).toBe(0);
    },
  );
});
