/**
 * `/v1/responses` warm-slot churn regression tests for block-paged models.
 *
 * Verifies that when `hasBlockPagedCache() === true`:
 * 1. Stateless `/v1/responses` requests (no `previous_response_id`, no
 *    `prompt_cache_key`) allocate via `createFreshSession()`, never touch or
 *    evict peers' warm slots, never adopt into `SessionRegistry`, dispose their
 *    own session on exit, and never stall waiting on unrelated pending disposals.
 * 2. Concurrent stateful `/v1/responses` chains (`previous_response_id` /
 *    `prompt_cache_key`) retain up to `maxConcurrentDispatches` warm sessions
 *    side by side without mutually evicting each other or waiting on
 *    `flushPendingDisposals()` when no eviction occurred.
 */

import type { IncomingMessage, ServerResponse } from 'node:http';
import { Readable, Writable } from 'node:stream';

import type { ChatResult, ToolCallResult } from '@mlx-node/core';
import { ChatSession, type SessionCapableModel } from '@mlx-node/lm/chat-session';
import { describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import { createHandler } from '../../packages/server/src/handler.js';
import { ModelRegistry } from '../../packages/server/src/registry.js';

function createMockReq(method: string, url: string, body?: unknown): IncomingMessage {
  const payload = body !== undefined ? JSON.stringify(body) : '';
  const readable = new Readable({
    read() {
      if (payload) this.push(payload);
      this.push(null);
    },
  });
  return Object.assign(readable, {
    method,
    url,
    headers: { 'content-type': 'application/json' },
  }) as unknown as IncomingMessage;
}

function createMockRes(): {
  res: ServerResponse;
  getStatus: () => number;
  getBody: () => string;
  getHeaders: () => Record<string, string | string[]>;
  waitForEnd: () => Promise<void>;
} {
  let status = 200;
  let body = '';
  const headers: Record<string, string | string[]> = {};
  let resolveEnd!: () => void;
  const ended = new Promise<void>((r) => {
    resolveEnd = r;
  });

  const writable = new Writable({
    write(chunk: Uint8Array | string, _encoding: string, callback: () => void) {
      body += chunk.toString();
      callback();
    },
  });
  writable.on('error', () => {});

  const resAny = writable as unknown as Record<string, unknown>;
  resAny.headersSent = false;
  resAny.writeHead = (s: number, h?: Record<string, string>) => {
    status = s;
    if (h) {
      for (const [k, v] of Object.entries(h)) {
        headers[k.toLowerCase()] = v;
      }
    }
    resAny.headersSent = true;
    return writable;
  };
  resAny.setHeader = (name: string, value: string) => {
    headers[name.toLowerCase()] = value;
  };
  resAny.getHeader = (name: string) => headers[name.toLowerCase()];

  const origEnd = writable.end.bind(writable);
  resAny.end = (chunkArg?: unknown, encodingArg?: unknown, cbArg?: unknown) => {
    let chunk: string | Uint8Array | undefined;
    let encoding: unknown;
    let cb: ((err?: Error | null) => void) | undefined;
    if (typeof chunkArg === 'function') {
      cb = chunkArg as (err?: Error | null) => void;
    } else {
      chunk = chunkArg as string | Uint8Array | undefined;
      if (typeof encodingArg === 'function') {
        cb = encodingArg as (err?: Error | null) => void;
      } else {
        encoding = encodingArg;
        if (typeof cbArg === 'function') {
          cb = cbArg as (err?: Error | null) => void;
        }
      }
    }
    if (chunk != null) body += chunk.toString();
    resAny.headersSent = true;
    origEnd(undefined, encoding as BufferEncoding, (err?: Error | null) => {
      if (cb) cb(err ?? null);
      resolveEnd();
    });
    return writable;
  };

  return {
    res: writable as unknown as ServerResponse,
    getStatus: () => status,
    getBody: () => body,
    getHeaders: () => headers,
    waitForEnd: () => ended,
  };
}

function makeChatResult(text = 'Hello!', cachedTokens = 0): ChatResult {
  return {
    text,
    toolCalls: [] as ToolCallResult[],
    thinkingEnabled: true,
    numTokens: 4,
    promptTokens: 8,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: text,
    cachedTokens,
    performance: undefined,
  };
}

function createPagedMockModel(
  opts: {
    maxConcurrent?: number;
    releaseCacheOwner?: ReturnType<typeof vi.fn>;
  } = {},
): SessionCapableModel {
  const maxConcurrent = opts.maxConcurrent ?? 4;
  const releaseCacheOwner = opts.releaseCacheOwner ?? vi.fn().mockResolvedValue(undefined);
  return {
    chatSessionStart: vi.fn(async () => makeChatResult('start-reply')),
    chatSessionContinue: vi.fn(async () => makeChatResult('continue-reply')),
    chatSessionContinueTool: vi.fn(async () => makeChatResult('tool-reply')),
    // eslint-disable-next-line @typescript-eslint/require-await
    chatStreamSessionStart: vi.fn(async function* () {
      yield {
        done: true as const,
        text: 'stream-reply',
        finishReason: 'stop',
        toolCalls: [],
        thinking: null,
        numTokens: 4,
        promptTokens: 8,
        reasoningTokens: 0,
        rawText: 'stream-reply',
        cachedTokens: 0,
      };
    }),
    // eslint-disable-next-line @typescript-eslint/require-await
    chatStreamSessionContinue: vi.fn(async function* () {
      yield {
        done: true as const,
        text: 'stream-continue',
        finishReason: 'stop',
        toolCalls: [],
        thinking: null,
        numTokens: 4,
        promptTokens: 8,
        reasoningTokens: 0,
        rawText: 'stream-continue',
        cachedTokens: 0,
      };
    }),
    // eslint-disable-next-line @typescript-eslint/require-await
    chatStreamSessionContinueTool: vi.fn(async function* () {
      yield {
        done: true as const,
        text: 'stream-tool',
        finishReason: 'stop',
        toolCalls: [],
        thinking: null,
        numTokens: 4,
        promptTokens: 8,
        reasoningTokens: 0,
        rawText: 'stream-tool',
        cachedTokens: 0,
      };
    }),
    resetCaches: vi.fn().mockResolvedValue(undefined),
    releaseCacheOwner,
    hasBlockPagedCache: vi.fn(() => true),
    maxConcurrentSequences: vi.fn(() => maxConcurrent),
  } as unknown as SessionCapableModel;
}

describe('/v1/responses paged warm-slot lifecycle', () => {
  it('stateless paged requests leave pre-seeded peer warm slots intact and do not block on unrelated pending disposals', async () => {
    let releaseBlockedOwner!: () => void;
    const blockedDisposal = new Promise<void>((resolve) => {
      releaseBlockedOwner = resolve;
    });
    const releaseCacheOwner = vi.fn((ownerId: string) => {
      if (ownerId === 'stale-evicted-owner') return blockedDisposal;
      return Promise.resolve(undefined);
    });
    const model = createPagedMockModel({ maxConcurrent: 4, releaseCacheOwner });
    const registry = new ModelRegistry();
    registry.register('paged-model', model);
    const sessionReg = registry.getSessionRegistry('paged-model')!;

    // Trigger an unrelated in-flight disposal that stays pending.
    const evictedPeer = new ChatSession(model);
    await evictedPeer.send('seed-evicted', { config: { cacheOwnerId: 'stale-evicted-owner' } });
    sessionReg.adopt('resp_evict_me', evictedPeer, null);
    sessionReg.drop('resp_evict_me');
    expect(sessionReg.pendingDisposalCount).toBe(1);

    // Pre-seed an active stateful peer warm slot.
    const livePeer = new ChatSession(model);
    await livePeer.send('seed-live', { config: { cacheOwnerId: 'live-peer-owner' } });
    sessionReg.adopt('resp_peer', livePeer, 'peer-sys');
    expect(sessionReg.size).toBe(1);

    const handler = createHandler(registry);
    const r1 = createMockRes();
    const r2 = createMockRes();

    // Both stateless requests must finish promptly WITHOUT waiting on `blockedDisposal`
    // and WITHOUT evicting `resp_peer`.
    await Promise.all([
      handler(createMockReq('POST', '/v1/responses', { model: 'paged-model', input: 'hello 1' }), r1.res),
      handler(createMockReq('POST', '/v1/responses', { model: 'paged-model', input: 'hello 2' }), r2.res),
    ]);
    await Promise.all([r1.waitForEnd(), r2.waitForEnd()]);

    expect(r1.getStatus()).toBe(200);
    expect(r2.getStatus()).toBe(200);
    expect(r1.getHeaders()['x-session-cache']).toBe('fresh');
    expect(r2.getHeaders()['x-session-cache']).toBe('fresh');
    // The peer warm slot is untouched, and neither stateless turn adopted into the registry.
    expect(sessionReg.size).toBe(1);
    const peerLookup = sessionReg.getOrCreate('resp_peer', 'peer-sys');
    expect(peerLookup.hit).toBe(true);
    expect(peerLookup.session).toBe(livePeer);

    // Clean up the blocked disposal.
    releaseBlockedOwner();
    await sessionReg.flushPendingDisposals();
    expect(sessionReg.pendingDisposalCount).toBe(0);
  });

  it('concurrent stateful chains on a paged model keep separate warm slots without evicting peers', async () => {
    const releaseCacheOwner = vi.fn().mockResolvedValue(undefined);
    const model = createPagedMockModel({ maxConcurrent: 4, releaseCacheOwner });
    const registry = new ModelRegistry();
    registry.register('paged-model', model);
    const sessionReg = registry.getSessionRegistry('paged-model')!;

    const storedRecords = new Map<string, Record<string, unknown>>();
    const mockStore = {
      store: vi.fn((record: Record<string, unknown>) => {
        storedRecords.set(record.id as string, record);
        return Promise.resolve();
      }),
      getChain: vi.fn((id: string) => {
        const out: Record<string, unknown>[] = [];
        let cursor: string | undefined = id;
        while (cursor) {
          const rec = storedRecords.get(cursor);
          if (!rec) break;
          out.unshift(rec);
          cursor = rec.previousResponseId as string | undefined;
        }
        return Promise.resolve(out);
      }),
      cleanupExpired: vi.fn(),
    };
    const handler = createHandler(registry, { store: mockStore as never });

    // Turn 1 (stateless) for Chain A and Chain B -> persisted to store, fresh sessions disposed.
    const t1A = createMockRes();
    const t1B = createMockRes();
    await Promise.all([
      handler(createMockReq('POST', '/v1/responses', { model: 'paged-model', input: 'chain A turn 1' }), t1A.res),
      handler(createMockReq('POST', '/v1/responses', { model: 'paged-model', input: 'chain B turn 1' }), t1B.res),
    ]);
    await Promise.all([t1A.waitForEnd(), t1B.waitForEnd()]);
    expect(t1A.getStatus()).toBe(200);
    expect(t1B.getStatus()).toBe(200);
    expect(sessionReg.size).toBe(0);
    const idA1 = (JSON.parse(t1A.getBody()) as { id: string }).id;
    const idB1 = (JSON.parse(t1B.getBody()) as { id: string }).id;

    // Turn 2 (stateful via previous_response_id) for Chain A and Chain B concurrently:
    // both adopt into the multi-warm registry (size = 2) with zero mutual eviction.
    releaseCacheOwner.mockClear();
    const t2A = createMockRes();
    const t2B = createMockRes();
    await Promise.all([
      handler(
        createMockReq('POST', '/v1/responses', {
          model: 'paged-model',
          previous_response_id: idA1,
          input: 'chain A turn 2',
        }),
        t2A.res,
      ),
      handler(
        createMockReq('POST', '/v1/responses', {
          model: 'paged-model',
          previous_response_id: idB1,
          input: 'chain B turn 2',
        }),
        t2B.res,
      ),
    ]);
    await Promise.all([t2A.waitForEnd(), t2B.waitForEnd()]);
    expect(t2A.getStatus()).toBe(200);
    expect(t2B.getStatus()).toBe(200);
    expect(sessionReg.size).toBe(2);
    expect(releaseCacheOwner).not.toHaveBeenCalled();
    const idA2 = (JSON.parse(t2A.getBody()) as { id: string }).id;
    const idB2 = (JSON.parse(t2B.getBody()) as { id: string }).id;

    // Turn 3 for Chain A and Chain B concurrently: both hit their warm slots and stay warm with zero evictions.
    const t3A = createMockRes();
    const t3B = createMockRes();
    await Promise.all([
      handler(
        createMockReq('POST', '/v1/responses', {
          model: 'paged-model',
          previous_response_id: idA2,
          input: 'chain A turn 3',
        }),
        t3A.res,
      ),
      handler(
        createMockReq('POST', '/v1/responses', {
          model: 'paged-model',
          previous_response_id: idB2,
          input: 'chain B turn 3',
        }),
        t3B.res,
      ),
    ]);
    await Promise.all([t3A.waitForEnd(), t3B.waitForEnd()]);

    expect(t3A.getStatus()).toBe(200);
    expect(t3B.getStatus()).toBe(200);
    expect(t3A.getHeaders()['x-session-cache']).toBe('hit');
    expect(t3B.getHeaders()['x-session-cache']).toBe('hit');
    expect(sessionReg.size).toBe(2);
    expect(releaseCacheOwner).not.toHaveBeenCalled();

    const idA3 = (JSON.parse(t3A.getBody()) as { id: string }).id;
    const idB3 = (JSON.parse(t3B.getBody()) as { id: string }).id;
    expect(sessionReg.getOrCreate(idA3, null).hit).toBe(true);
    expect(sessionReg.getOrCreate(idB3, null).hit).toBe(true);
  });

  it('retries a one-shot disposal failure on a stateless paged turn without blocking on unrelated pending disposals', async () => {
    let releaseBlockedOwner!: () => void;
    const blockedDisposal = new Promise<void>((resolve) => {
      releaseBlockedOwner = resolve;
    });
    const failedOnce = new Set<string>();
    const releaseCacheOwner = vi.fn((ownerId: string) => {
      if (ownerId === 'stale-evicted-owner') return blockedDisposal;
      if (!failedOnce.has(ownerId)) {
        failedOnce.add(ownerId);
        return Promise.reject(new Error('transient release failure'));
      }
      return Promise.resolve(undefined);
    });
    const model = createPagedMockModel({ maxConcurrent: 4, releaseCacheOwner });
    const registry = new ModelRegistry();
    registry.register('paged-model', model);
    const sessionReg = registry.getSessionRegistry('paged-model')!;
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      // Unrelated eviction stays blocked in pendingDisposals throughout.
      const evictedPeer = new ChatSession(model);
      await evictedPeer.send('seed-evicted', { config: { cacheOwnerId: 'stale-evicted-owner' } });
      sessionReg.adopt('resp_evict_me', evictedPeer, null);
      sessionReg.drop('resp_evict_me');
      expect(sessionReg.pendingDisposalCount).toBe(1);

      const handler = createHandler(registry);
      const r1 = createMockRes();
      await handler(createMockReq('POST', '/v1/responses', { model: 'paged-model', input: 'hello 1' }), r1.res);
      await r1.waitForEnd();

      expect(r1.getStatus()).toBe(200);
      // The one-shot failure was immediately retried and cleared without waiting on blockedDisposal.
      expect(sessionReg.hasFailedDisposals).toBe(false);
      expect(sessionReg.pendingDisposalCount).toBe(1);

      const statelessCalls = releaseCacheOwner.mock.calls
        .map(([ownerId]) => ownerId as string)
        .filter((ownerId) => ownerId !== 'stale-evicted-owner');
      expect(statelessCalls).toHaveLength(2);
      expect(statelessCalls[0]).toBe(statelessCalls[1]);
    } finally {
      releaseBlockedOwner();
      await sessionReg.flushPendingDisposals();
      consoleError.mockRestore();
    }

    expect(sessionReg.pendingDisposalCount).toBe(0);
  });

  it('subsequent stateless paged turn retries failedDisposals left over from a prior twice-failed disposal', async () => {
    let releaseBlockedOwner!: () => void;
    const blockedDisposal = new Promise<void>((resolve) => {
      releaseBlockedOwner = resolve;
    });
    let firstStatelessOwner: string | null = null;
    let firstOwnerAttempts = 0;
    const releaseCacheOwner = vi.fn((ownerId: string) => {
      if (ownerId === 'stale-evicted-owner') return blockedDisposal;
      if (firstStatelessOwner === null) {
        firstStatelessOwner = ownerId;
      }
      if (ownerId === firstStatelessOwner) {
        firstOwnerAttempts += 1;
        // Fail both initial dispose() and the bounded finally retry on turn 1.
        if (firstOwnerAttempts <= 2) {
          return Promise.reject(new Error(`release failure #${firstOwnerAttempts}`));
        }
      }
      return Promise.resolve(undefined);
    });
    const model = createPagedMockModel({ maxConcurrent: 4, releaseCacheOwner });
    const registry = new ModelRegistry();
    registry.register('paged-model', model);
    const sessionReg = registry.getSessionRegistry('paged-model')!;
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      // Unrelated blocked eviction in pendingDisposals.
      const evictedPeer = new ChatSession(model);
      await evictedPeer.send('seed-evicted', { config: { cacheOwnerId: 'stale-evicted-owner' } });
      sessionReg.adopt('resp_evict_me', evictedPeer, null);
      sessionReg.drop('resp_evict_me');

      const handler = createHandler(registry);
      const r1 = createMockRes();
      await handler(createMockReq('POST', '/v1/responses', { model: 'paged-model', input: 'turn 1' }), r1.res);
      await r1.waitForEnd();

      expect(r1.getStatus()).toBe(200);
      expect(firstOwnerAttempts).toBe(2);
      expect(sessionReg.hasFailedDisposals).toBe(true);
      expect(sessionReg.pendingDisposalCount).toBe(2);

      // A second stateless-only paged request retries and clears the stranded
      // failed disposal without waiting on the unrelated blocked eviction.
      const r2 = createMockRes();
      await handler(createMockReq('POST', '/v1/responses', { model: 'paged-model', input: 'turn 2' }), r2.res);
      await r2.waitForEnd();

      expect(r2.getStatus()).toBe(200);
      expect(firstOwnerAttempts).toBe(3);
      expect(sessionReg.hasFailedDisposals).toBe(false);
      // Only the unrelated blocked eviction remains pending.
      expect(sessionReg.pendingDisposalCount).toBe(1);
    } finally {
      releaseBlockedOwner();
      await sessionReg.flushPendingDisposals();
      consoleError.mockRestore();
    }

    expect(sessionReg.pendingDisposalCount).toBe(0);
  });

  it('periodic sweep() clears a stranded stateless paged failedDisposal even without follow-up traffic', async () => {
    let attempts = 0;
    const releaseCacheOwner = vi.fn(() => {
      attempts += 1;
      if (attempts <= 2) {
        return Promise.reject(new Error(`release failure #${attempts}`));
      }
      return Promise.resolve(undefined);
    });
    const model = createPagedMockModel({ maxConcurrent: 4, releaseCacheOwner });
    const registry = new ModelRegistry();
    registry.register('paged-model', model);
    const sessionReg = registry.getSessionRegistry('paged-model')!;
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      const handler = createHandler(registry);
      const r1 = createMockRes();
      await handler(createMockReq('POST', '/v1/responses', { model: 'paged-model', input: 'solo turn' }), r1.res);
      await r1.waitForEnd();

      expect(r1.getStatus()).toBe(200);
      expect(attempts).toBe(2);
      expect(sessionReg.hasFailedDisposals).toBe(true);
      expect(sessionReg.pendingDisposalCount).toBe(1);

      // No follow-up request arrives — periodic sweep() reclaims the failed disposal.
      sessionReg.sweep();
      await vi.waitFor(() => {
        expect(sessionReg.pendingDisposalCount).toBe(0);
      });
      expect(attempts).toBe(3);
      expect(sessionReg.hasFailedDisposals).toBe(false);
    } finally {
      consoleError.mockRestore();
    }
  });
});
