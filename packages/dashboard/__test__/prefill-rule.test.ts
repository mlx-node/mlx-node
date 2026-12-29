import { describe, expect, it } from 'vite-plus/test';

import { prefillTps, type StoredTurn } from '../src/api/turn-math.js';
import { PREFILL_MIN_TOKENS, prefillRate } from '../src/prefill-rule.js';

function turn(numbers: Partial<StoredTurn>): StoredTurn {
  return {
    ttftMs: null,
    prefillMs: null,
    ownPrefillMs: null,
    prefillTokens: null,
    decodeTps: null,
    durationMs: null,
    queueMs: null,
    loadWaitMs: null,
    resolveMs: null,
    preDispatchMs: null,
    waitMs: null,
    slotMs: null,
    prepareMs: null,
    promptTokens: null,
    cachedTokens: null,
    outputTokens: null,
    ctxWindow: null,
    ...numbers,
  };
}

describe('prefill rule', () => {
  it('rates a prefill from the floor up', () => {
    expect(PREFILL_MIN_TOKENS).toBe(256);
    expect(prefillRate(255, 100)).toBeNull();
    expect(prefillRate(256, 100)).toBe(2560);
  });

  it('applies the floor per call for a sum over calls', () => {
    expect(prefillRate(600, 300, 3)).toBeNull();
    expect(prefillRate(600, 300, 2)).toBe(2000);
  });

  it('gives no rate for a missing or empty window', () => {
    expect(prefillRate(null, 100)).toBeNull();
    expect(prefillRate(400, null)).toBeNull();
    expect(prefillRate(400, 0)).toBeNull();
    expect(prefillRate(400, 100, 0)).toBeNull();
  });

  it('agrees with the speed of a turn at the floor', () => {
    const speed = (prefillTokens: number): number | null => prefillTps(turn({ prefillMs: 100, prefillTokens }));
    expect([speed(255), speed(256)]).toEqual([prefillRate(255, 100), prefillRate(256, 100)]);
    expect([speed(255), speed(256)]).toEqual([null, 2560]);
  });

  it("times a turn's prefill by the GPU's own part, and by the wall clock when that is missing or 0", () => {
    const speed = (ownPrefillMs: number | null, prefillTokens = 4000): number | null =>
      prefillTps(turn({ prefillMs: 2000, ownPrefillMs, prefillTokens }));
    expect(speed(400)).toBe(10_000);
    expect(speed(null)).toBe(2000);
    expect(speed(0)).toBe(2000);
    expect(speed(400, 200)).toBeNull();
  });
});
