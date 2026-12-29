import { dirname, join } from 'node:path';

import { AgentSessionsReader } from '../agent-sessions/reader.js';
import { sweepTombstones } from '../agent-sessions/writes.js';
import type { IngestPassResult, IngestSummary, WorkerApiContext } from '../api/context.js';
import { dispatchWorker } from '../api/dispatch.js';
import { toFailure, type ApiResponse } from '../api/errors.js';
import { clearStateTierScanCache } from '../cache.js';
import { readWorkIndexSync } from '../chat/index-file.js';
import { openDashboardDb } from '../db/open.js';
import { SnapshotStore } from '../export/export.js';
import { ingestRuntime } from '../ingest/runtime.js';
import { ingestTraces } from '../ingest/traces.js';
import { metricsContextDir } from '../paths.js';
import { closePrefixCacheWalks } from '../prefix-cache.js';
import { TotalsFill } from '../trace-totals/fill.js';
import type { DbWorkerBootstrap } from './protocol.js';

export interface DbWorkerEngineCall {
  method: string;
  path: string;
  body?: unknown;
  bodyError?: string;
}

export interface DbWorkerEngine {
  call(message: DbWorkerEngineCall): Promise<ApiResponse>;
  ingest(): Promise<IngestSummary>;
  drain(): Promise<void>;
  close(): Promise<void>;
}

/**
 * Core SQLite + synchronous-FS dispatch engine owned by the database worker
 * thread in production and optionally run in-process by API tests.
 */
export function createDbWorkerEngine(boot: DbWorkerBootstrap): DbWorkerEngine {
  const {
    dbPath,
    modelsDir,
    tracesDir,
    runtimeDir,
    cacheRoot,
    prefixCacheRoot,
    agentHome,
    chatAgentHome,
    personalAgentHome,
    chatIndexPath,
    scratchFolders,
    exportDir,
  } = boot;
  const browserShotsDir = boot.browserShotsDir ?? join(dirname(chatIndexPath), 'browser-shots');
  const contextSizesDir = boot.contextSizesDir ?? metricsContextDir();
  const composerDir = join(dirname(chatIndexPath), 'composer');

  const dash = openDashboardDb(dbPath);
  const fill = new TotalsFill(dash.sqlite);

  // Serialize ingests so overlapping timer/boot/manual runs never interleave
  // SQLite transactions. `doIngest` never throws, so a failed run cannot poison
  // the chain for later callers (a rejected promise would skip every queued
  // `.then`).
  const doIngest = async (): Promise<IngestSummary> => {
    let traces: IngestPassResult;
    let runtime: IngestPassResult;
    try {
      traces = await ingestTraces(dash, tracesDir);
    } catch (err) {
      traces = { files: 0, records: 0, pruned: 0, warnings: [String(err)] };
    }
    try {
      runtime = await ingestRuntime(dash, runtimeDir);
    } catch (err) {
      runtime = { files: 0, records: 0, pruned: 0, warnings: [String(err)] };
    }
    return { traces, runtime };
  };

  let ingestChain: Promise<IngestSummary> = Promise.resolve({
    traces: { files: 0, records: 0, pruned: 0, warnings: [] },
    runtime: { files: 0, records: 0, pruned: 0, warnings: [] },
  });

  const runIngest = (): Promise<IngestSummary> => {
    ingestChain = ingestChain.then(() => fill.during(doIngest));
    return ingestChain;
  };

  /**
   * Await the ingest chain to its FIXPOINT, re-reading after each await: a caller
   * can queue another rescan while we wait.
   */
  const drainIngest = async (): Promise<void> => {
    let awaited: Promise<IngestSummary> | null = null;
    while (awaited !== ingestChain) {
      awaited = ingestChain;
      await awaited;
    }
  };

  const ctx: WorkerApiContext = {
    dash,
    modelsDir,
    tracesDir,
    runtimeDir,
    cacheRoot,
    prefixCacheRoot,
    agentHome,
    runIngest,
    agentSessions: new AgentSessionsReader({ agentHome, browserShotsDir }),
    chatSessions: new AgentSessionsReader({ agentHome: chatAgentHome, origin: 'chat', browserShotsDir }),
    personalSessions: new AgentSessionsReader({ agentHome: personalAgentHome, origin: 'personal' }),
    chatIndex: () => readWorkIndexSync(chatIndexPath),
    scratchFolders,
    contextSizesDir,
    composerDir,
    exportDir,
    exportSnapshots: new SnapshotStore(),
    traceTotalsSettled: () => fill.settled(),
  };

  sweepTombstones(ctx.agentSessions.sessionsRoot, browserShotsDir);
  sweepTombstones(ctx.chatSessions.sessionsRoot, browserShotsDir);

  let closed = false;

  return {
    async call(message: DbWorkerEngineCall): Promise<ApiResponse> {
      try {
        // A constant, trusted base: only the path + query of `message.path` are used.
        const url = new URL(message.path, 'http://localhost');
        return await fill.during(() =>
          dispatchWorker(ctx, {
            method: message.method,
            pathname: url.pathname,
            query: url.searchParams,
            body: message.body,
            ...(message.bodyError !== undefined ? { bodyError: message.bodyError } : {}),
          }),
        );
      } catch (err) {
        return toFailure(err);
      }
    },
    ingest: runIngest,
    drain: drainIngest,
    async close(): Promise<void> {
      if (closed) return;
      closed = true;
      fill.stop();
      await drainIngest();
      dash.close();
      closePrefixCacheWalks();
      clearStateTierScanCache();
    },
  };
}
