import type { ChatMessage, ChatStreamChunk, ChatStreamHandle, ChatStreamProgress } from '@mlx-node/core';
import type { ChatStreamEvent, ChatStreamControl } from '@mlx-node/lm';
import { _runChatStream } from '@mlx-node/lm';
import { describe, it, expect, vi } from 'vite-plus/test';

/**
 * Creates a fake native chatStream callback method that emits `numTokens`
 * delta chunks followed by a final done chunk, matching the Rust signature.
 */
function fakeNativeMethod(numTokens: number) {
  return (
    _messages: unknown[],
    _config: unknown,
    callback: (err: Error | null, chunk: ChatStreamChunk) => void,
  ): Promise<ChatStreamHandle> => {
    let cancelledFlag = false;
    const handle = {
      cancel: () => {
        cancelledFlag = true;
      },
    } as ChatStreamHandle;

    setTimeout(() => {
      for (let i = 0; i < numTokens; i++) {
        if (cancelledFlag) break;
        callback(null, { text: `token${i}`, done: false } as ChatStreamChunk);
      }
      if (!cancelledFlag) {
        callback(null, {
          text: 'final text',
          done: true,
          finishReason: 'eos',
          toolCalls: [],
          thinking: 'some thinking',
          thinkingEnabled: true,
          numTokens,
          rawText: 'raw final text',
        } as ChatStreamChunk);
      }
    }, 0);

    return Promise.resolve(handle);
  };
}

describe('_runChatStream bridge', () => {
  it('should yield delta chunks followed by a final chunk', async () => {
    const events: ChatStreamEvent[] = [];
    const messages: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
    const native = fakeNativeMethod(3);
    const gen = _runChatStream((callback) => native(messages, null, callback));

    for await (const event of gen) {
      events.push(event);
    }

    expect(events).toHaveLength(4);
    expect(events[0]).toEqual({ text: 'token0', done: false });
    expect(events[1]).toEqual({ text: 'token1', done: false });
    expect(events[2]).toEqual({ text: 'token2', done: false });
    expect(events[3].done).toBe(true);
  });

  it('should preserve native reasoning flags on delta chunks', async () => {
    const native = (
      _messages: unknown[],
      _config: unknown,
      callback: (err: Error | null, chunk: ChatStreamChunk) => void,
    ): Promise<ChatStreamHandle> => {
      const handle = { cancel: () => {} } as ChatStreamHandle;
      setTimeout(() => {
        callback(null, {
          text: 'camel',
          done: false,
          isReasoning: true,
        } as ChatStreamChunk);
        callback(null, {
          text: 'snake',
          done: false,
          isReasoning: true,
        } as ChatStreamChunk);
        callback(null, {
          text: 'done',
          done: true,
          finishReason: 'stop',
          toolCalls: [],
          thinkingEnabled: true,
          numTokens: 2,
          rawText: 'done',
        } as ChatStreamChunk);
      }, 0);
      return Promise.resolve(handle);
    };

    const events: ChatStreamEvent[] = [];
    const messages: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
    for await (const event of _runChatStream((callback) => native(messages, null, callback))) {
      events.push(event);
    }

    expect(events[0]).toEqual({
      text: 'camel',
      done: false,
      isReasoning: true,
    });
    expect(events[1]).toEqual({
      text: 'snake',
      done: false,
      isReasoning: true,
    });
  });

  it('should populate final chunk fields correctly', async () => {
    let finalEvent: ChatStreamEvent | null = null;
    const messages: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
    const native = fakeNativeMethod(2);
    const gen = _runChatStream((callback) => native(messages, null, callback));

    for await (const event of gen) {
      if (event.done) finalEvent = event;
    }

    // The native chunk does NOT carry `cachedTokens` — it is not part
    // of the native `ChatStreamChunk` shape today. The bridge must
    // therefore leave `cachedTokens` off the final event entirely (not
    // synthesize a `0`), so downstream consumers can distinguish
    // "unknown / not plumbed" from "zero reuse". Assert the field is
    // absent.
    expect(finalEvent).toEqual({
      text: 'final text',
      done: true,
      finishReason: 'eos',
      toolCalls: [],
      thinking: 'some thinking',
      thinkingEnabled: true,
      numTokens: 2,
      promptTokens: 0,
      reasoningTokens: 0,
      rawText: 'raw final text',
      performance: undefined,
    });
    expect((finalEvent as ChatStreamEvent | null)?.done).toBe(true);
    // Field must be absent, not just falsy — a `0` here would be a
    // fabricated value.
    expect(finalEvent !== null && 'cachedTokens' in finalEvent).toBe(false);
  });

  it('propagates native cachedTokens verbatim when the native chunk carries it', async () => {
    // Forward-compatibility: once the native `ChatStreamChunk` grows a
    // `cachedTokens` field (e.g. when streaming begins to surface
    // prefix-cache counts through the `start` chunk), the bridge must
    // propagate it to the final event. Today the native side does
    // not populate it, but the bridge still honours the field if
    // present so this switch-on behaves correctly when it lands.
    const native = (
      _messages: unknown[],
      _config: unknown,
      callback: (err: Error | null, chunk: ChatStreamChunk) => void,
    ): Promise<ChatStreamHandle> => {
      const handle = { cancel: () => {} } as ChatStreamHandle;
      setTimeout(() => {
        callback(null, {
          text: 'done',
          done: true,
          finishReason: 'stop',
          toolCalls: [],
          thinking: null,
          thinkingEnabled: true,
          numTokens: 1,
          rawText: 'done',
          cachedTokens: 17,
        } as unknown as ChatStreamChunk);
      }, 0);
      return Promise.resolve(handle);
    };

    let finalEvent: ChatStreamEvent | null = null;
    const messages: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
    const gen = _runChatStream((callback) => native(messages, null, callback));
    for await (const event of gen) {
      if (event.done) finalEvent = event;
    }

    expect(finalEvent).not.toBeNull();
    if (finalEvent && finalEvent.done) {
      expect(finalEvent.cachedTokens).toBe(17);
    }
  });

  // Mutation: drop the four copies from the terminal chunk → red.
  it('copies the native thought outcome to the final event when the chunk carries it', async () => {
    const native = (
      _messages: unknown[],
      _config: unknown,
      callback: (err: Error | null, chunk: ChatStreamChunk) => void,
    ): Promise<ChatStreamHandle> => {
      const handle = { cancel: () => {} } as ChatStreamHandle;
      setTimeout(() => {
        callback(null, {
          text: 'done',
          done: true,
          finishReason: 'length',
          toolCalls: [],
          thinking: null,
          thinkingEnabled: true,
          numTokens: 1,
          rawText: 'done',
          reasoningClose: 'budget',
          reasoningCutAt: 12_000,
          reasoningCyclePeriod: 930,
          reasoningStrayCloses: 0,
        } as unknown as ChatStreamChunk);
      }, 0);
      return Promise.resolve(handle);
    };
    let finalEvent: ChatStreamEvent | null = null;
    const gen = _runChatStream((callback) => native([{ role: 'user', content: 'Hi' }], null, callback));
    for await (const event of gen) {
      if (event.done) finalEvent = event;
    }
    expect(finalEvent).toMatchObject({
      reasoningClose: 'budget',
      reasoningCutAt: 12_000,
      reasoningCyclePeriod: 930,
      reasoningStrayCloses: 0,
    });
  });

  it('should cancel generation on break via finally block', async () => {
    let cancelCalled = false;
    const native = (
      _messages: unknown[],
      _config: unknown,
      callback: (err: Error | null, chunk: ChatStreamChunk) => void,
    ): Promise<ChatStreamHandle> => {
      const handle = {
        cancel: () => {
          cancelCalled = true;
        },
      } as ChatStreamHandle;

      setTimeout(() => {
        for (let i = 0; i < 100; i++) {
          callback(null, { text: `t${i}`, done: false } as ChatStreamChunk);
        }
        callback(null, {
          text: '',
          done: true,
          finishReason: 'length',
          thinkingEnabled: true,
          numTokens: 100,
        } as ChatStreamChunk);
      }, 0);

      return Promise.resolve(handle);
    };

    const events: string[] = [];
    const messages: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
    for await (const event of _runChatStream((callback) => native(messages, null, callback))) {
      if (!event.done) {
        events.push(event.text);
        if (events.length >= 3) break;
      }
    }

    expect(events).toHaveLength(3);
    expect(cancelCalled).toBe(true);
  });

  it('aborting a stream does not double-cancel the native handle', async () => {
    const cancelSpy = vi.fn();
    const native = (
      _messages: unknown[],
      _config: unknown,
      callback: (err: Error | null, chunk: ChatStreamChunk) => void,
    ): Promise<ChatStreamHandle> => {
      const handle = { cancel: cancelSpy } as unknown as ChatStreamHandle;
      // Drip tokens slowly so the abort fires mid-stream.
      const interval = setInterval(() => {
        callback(null, { text: 't', done: false } as ChatStreamChunk);
      }, 5);
      // Unref isn't available on the returned Timeout in all envs, but
      // the clearInterval hook below handles teardown deterministically.
      (handle as unknown as { _stop: () => void })._stop = () => clearInterval(interval);
      return Promise.resolve(handle);
    };

    const controller = new AbortController();
    const messages: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
    const gen = _runChatStream((callback) => native(messages, null, callback), controller.signal);

    const events: ChatStreamEvent[] = [];
    const collect = (async () => {
      for await (const event of gen) {
        events.push(event);
        if (events.length === 1) controller.abort();
      }
    })();

    await collect;
    // Stop the native "decode" loop now that the stream has unwound.
    // (Safe even if the handle type-cast didn't carry `_stop` — we only
    // assert on cancelSpy call count here.)
    expect(cancelSpy).toHaveBeenCalledTimes(1);
  });

  it('aborted stream completes cleanly when native cancel throws on second call', async () => {
    let cancelCalls = 0;
    const native = (
      _messages: unknown[],
      _config: unknown,
      callback: (err: Error | null, chunk: ChatStreamChunk) => void,
    ): Promise<ChatStreamHandle> => {
      const handle = {
        cancel: () => {
          cancelCalls++;
          if (cancelCalls >= 2) {
            throw new Error('double-cancel: native backend already torn down');
          }
        },
      } as ChatStreamHandle;
      setTimeout(() => {
        // Emit one token so the consumer can trigger abort after receiving it.
        callback(null, { text: 'hello', done: false } as ChatStreamChunk);
      }, 0);
      return Promise.resolve(handle);
    };

    const controller = new AbortController();
    const messages: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
    const events: ChatStreamEvent[] = [];

    // The generator must complete cleanly — no unexpected error — even
    // if the cancelOnce guard is bypassed and the second cancel throws.
    await (async () => {
      for await (const event of _runChatStream((callback) => native(messages, null, callback), controller.signal)) {
        events.push(event);
        if (events.length === 1) controller.abort();
      }
    })();

    // Exactly one `cancel()` should have reached the native handle; the
    // second call site routes through `cancelOnce` and becomes a no-op.
    expect(cancelCalls).toBe(1);
    // The delta we received before the abort must still surface.
    expect(events).toHaveLength(1);
    expect(events[0]).toEqual({ text: 'hello', done: false });
  });

  it('should propagate errors from callback', async () => {
    const native = (
      _messages: unknown[],
      _config: unknown,
      callback: (err: Error | null, chunk: ChatStreamChunk) => void,
    ): Promise<ChatStreamHandle> => {
      setTimeout(() => {
        callback(new Error('generation failed'), null as unknown as ChatStreamChunk);
      }, 0);
      return Promise.resolve({ cancel: () => {} } as ChatStreamHandle);
    };

    const messages: ChatMessage[] = [{ role: 'user', content: 'Hi' }];
    await expect(async () => {
      for await (const _event of _runChatStream((callback) => native(messages, null, callback))) {
        // Should throw
      }
    }).rejects.toThrow('generation failed');
  });

  it('bounds callback backlog and cancels native production when the consumer is stalled', async () => {
    const cancel = vi.fn();
    let callback!: (err: Error | null, chunk: ChatStreamChunk) => void;
    const gen = _runChatStream((cb) => {
      callback = cb;
      return Promise.resolve({ cancel } as unknown as ChatStreamHandle);
    });

    // Start the adapter without consuming a yielded event, then emulate a
    // native producer that outruns the JS consumer by a wide margin.
    const first = gen.next();
    await Promise.resolve();
    for (let i = 0; i < 1_024; i += 1) {
      callback(null, { text: String(i), done: false } as ChatStreamChunk);
    }

    expect(cancel).toHaveBeenCalledTimes(1);
    await expect(
      (async () => {
        await first;
        for await (const _event of gen) {
          // Drain until the bounded-backlog sentinel becomes observable.
        }
      })(),
    ).rejects.toThrow('Native chat stream backlog exceeded 64 buffered events');
    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it('uses credit-based flow control without aborting when the handle exposes enableFlowControl/ackEvents', async () => {
    const cancel = vi.fn();
    let windowSize = Number.POSITIVE_INFINITY;
    let inFlight = 0;
    const enableFlowControl = vi.fn((w: number) => {
      windowSize = w;
    });
    let callback!: (err: Error | null, chunk: ChatStreamChunk) => void;
    let nextToSend = 0;
    const totalDeltas = 120;
    const pumpMore = (): void => {
      while (nextToSend < totalDeltas && inFlight < windowSize) {
        inFlight += 1;
        const idx = nextToSend;
        nextToSend += 1;
        callback(null, { text: String(idx), done: false } as ChatStreamChunk);
      }
      if (nextToSend === totalDeltas) {
        nextToSend += 1;
        callback(null, {
          text: '',
          done: true,
          finishReason: 'stop',
          toolCalls: [],
          thinkingEnabled: false,
          numTokens: totalDeltas,
          rawText: '',
        } as ChatStreamChunk);
      }
    };
    const ackEvents = vi.fn((count: number) => {
      inFlight = Math.max(0, inFlight - count);
      pumpMore();
    });

    const gen = _runChatStream((cb) => {
      callback = cb;
      return Promise.resolve({
        cancel,
        enableFlowControl,
        ackEvents,
      } as unknown as ChatStreamHandle);
    });

    const first = gen.next();
    await Promise.resolve();
    expect(enableFlowControl).toHaveBeenCalledWith(64);

    // Fill the initial 64-event window while consumer is paused.
    pumpMore();
    expect(nextToSend).toBe(64);
    expect(inFlight).toBe(64);
    expect(cancel).not.toHaveBeenCalled();

    // Now drain all 120 deltas + terminal event cleanly.
    const received: string[] = [];
    const firstResult = await first;
    expect(firstResult.done).toBe(false);
    received.push(firstResult.value.text);
    for await (const event of gen) {
      if (!event.done) {
        received.push(event.text);
      } else {
        expect(event.numTokens).toBe(totalDeltas);
      }
    }
    expect(received.length).toBe(totalDeltas);
    expect(ackEvents).toHaveBeenCalledTimes(totalDeltas);
    expect(cancel).toHaveBeenCalledTimes(1); // finally cleanup
  });

  it('fills the progress ref once the native handle resolves and clears it when the stream ends', async () => {
    const snapshot = { phase: 'prefill', prefillTotal: 10, prefillDone: 4 } as ChatStreamProgress;
    const progress = vi.fn(() => snapshot);
    let callback!: (err: Error | null, chunk: ChatStreamChunk) => void;
    let resolveHandle!: (handle: ChatStreamHandle) => void;
    const ref: ChatStreamControl = { read: null, stop: null };
    const gen = _runChatStream(
      (cb) => {
        callback = cb;
        return new Promise<ChatStreamHandle>((resolve) => {
          resolveHandle = resolve;
        });
      },
      undefined,
      ref,
    );

    const first = gen.next();
    await Promise.resolve();
    expect(ref.read).toBeNull();

    resolveHandle({ cancel: vi.fn(), progress } as unknown as ChatStreamHandle);
    await vi.waitFor(() => expect(ref.read).not.toBeNull());
    expect(ref.read!()).toBe(snapshot);
    expect(progress).toHaveBeenCalledTimes(1);

    callback(null, { text: 'a', done: false } as ChatStreamChunk);
    expect((await first).value).toEqual({ text: 'a', done: false });
    expect(ref.read).not.toBeNull();

    callback(null, {
      text: 'a',
      done: true,
      finishReason: 'stop',
      toolCalls: [],
      thinkingEnabled: false,
      numTokens: 1,
      rawText: 'a',
    } as ChatStreamChunk);
    expect((await gen.next()).done).toBe(false);
    expect((await gen.next()).done).toBe(true);
    expect(ref.read).toBeNull();
  });

  it('clears the progress ref when the consumer stops early or the stream throws', async () => {
    const handle = { cancel: vi.fn(), progress: vi.fn(() => ({ phase: 'decode' })) } as unknown as ChatStreamHandle;

    const brokenRef: ChatStreamControl = { read: null, stop: null };
    let brokenCallback!: (err: Error | null, chunk: ChatStreamChunk) => void;
    const broken = _runChatStream(
      (cb) => {
        brokenCallback = cb;
        return Promise.resolve(handle);
      },
      undefined,
      brokenRef,
    );
    const pending = broken.next();
    await vi.waitFor(() => expect(brokenRef.read).not.toBeNull());
    brokenCallback(new Error('native failure'), { text: '', done: false } as ChatStreamChunk);
    await expect(pending).rejects.toThrow('native failure');
    expect(brokenRef.read).toBeNull();

    const earlyRef: ChatStreamControl = { read: null, stop: null };
    const native = fakeNativeMethod(3);
    const early = _runChatStream((cb) => native([], null, cb), undefined, earlyRef);
    expect((await early.next()).value).toEqual({ text: 'token0', done: false });
    expect(earlyRef.read).not.toBeNull();
    await early.return(undefined);
    expect(earlyRef.read).toBeNull();
  });

  // Splash `RuntimeCall._request_end`: one latch for cancel and stop; a stop
  // reads on to the native done chunk.
  // Mutation: a stop pushes the abort marker; (a) yields no done event.
  it('stop shares the cancel latch and reads on to the done chunk', async () => {
    const doneChunk = {
      text: 'a',
      done: true,
      finishReason: 'stop',
      toolCalls: [],
      thinkingEnabled: false,
      numTokens: 1,
      rawText: 'a',
    } as unknown as ChatStreamChunk;
    const fakeHandle = () => {
      const cancel = vi.fn();
      const stop = vi.fn();
      return { cancel, stop, handle: { cancel, stop, progress: vi.fn() } as unknown as ChatStreamHandle };
    };

    const a = fakeHandle();
    const control: ChatStreamControl = { read: null, stop: null };
    let callback!: (err: Error | null, chunk: ChatStreamChunk) => void;
    const gen = _runChatStream(
      (cb) => {
        callback = cb;
        return Promise.resolve(a.handle);
      },
      undefined,
      control,
    );
    const first = gen.next();
    await vi.waitFor(() => expect(control.read).not.toBeNull());
    expect(control.stop!()).toBe(true);
    expect(control.stop!()).toBe(false);
    callback(null, doneChunk);
    const done = await first;
    expect(done.done).toBe(false);
    expect((done.value as ChatStreamEvent).done).toBe(true);
    expect((await gen.next()).done).toBe(true);
    expect(a.stop).toHaveBeenCalledTimes(1);
    expect(a.cancel).not.toHaveBeenCalled();
    expect(control.stop).toBeNull();

    const b = fakeHandle();
    const early: ChatStreamControl = { read: null, stop: null };
    let resolveHandle!: (handle: ChatStreamHandle) => void;
    let earlyCallback!: (err: Error | null, chunk: ChatStreamChunk) => void;
    const pending = _runChatStream(
      (cb) => {
        earlyCallback = cb;
        return new Promise<ChatStreamHandle>((resolve) => {
          resolveHandle = resolve;
        });
      },
      undefined,
      early,
    );
    const next = pending.next();
    await Promise.resolve();
    expect(early.stop!()).toBe(true);
    expect(b.stop).not.toHaveBeenCalled();
    resolveHandle(b.handle);
    await vi.waitFor(() => expect(b.stop).toHaveBeenCalledTimes(1));
    earlyCallback(null, doneChunk);
    expect(((await next).value as ChatStreamEvent).done).toBe(true);
    expect((await pending.next()).done).toBe(true);
    expect(b.stop).toHaveBeenCalledTimes(1);
    expect(b.cancel).not.toHaveBeenCalled();

    const c = fakeHandle();
    const aborted: ChatStreamControl = { read: null, stop: null };
    const controller = new AbortController();
    const cancelled = _runChatStream(() => Promise.resolve(c.handle), controller.signal, aborted);
    const last = cancelled.next();
    await vi.waitFor(() => expect(aborted.read).not.toBeNull());
    controller.abort();
    expect(aborted.stop!()).toBe(false);
    expect((await last).done).toBe(true);
    expect(c.cancel).toHaveBeenCalledTimes(1);
    expect(c.stop).not.toHaveBeenCalled();
  });
});
