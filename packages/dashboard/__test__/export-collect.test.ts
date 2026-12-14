import { appendFileSync, cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { AgentSessionsReader } from '../src/agent-sessions/reader.js';
import { modelSwitchNote } from '../src/chat/agent/about.js';
import { promptParams } from '../src/chat/agent/profiles.js';
import { MODEL_NOTE_MARKER } from '../src/chat/attachment-rule.js';
import { writeBrowserShot } from '../src/chat/browser-shots.js';
import { formatShotText } from '../src/chat/browser/result-text.js';
import { openDashboardDb, type DashboardDb } from '../src/db/open.js';
import { traces } from '../src/db/schema.js';
import { collectSession, SnapshotTooLargeError, type SessionPick } from '../src/export/collect.js';
import { ingestTraces } from '../src/ingest/traces.js';

const FIXTURE_HOME = fileURLToPath(new URL('./fixtures/grok-sessions/home', import.meta.url));
const P = '01a20000-0000-7000-8000-00000000000a';
const PROJ = '%2FUsers%2Fdev%2Fproj';
const LOG_BYTES = 64 * 1024;
const LOGS = 4;

let dir: string;
let db: DashboardDb;

function pick(): SessionPick {
  const reader = new AgentSessionsReader({ agentHome: join(dir, 'home'), defaultAgentHome: join(dir, 'home') });
  const index = reader.scan();
  const ref = index.sessions.get(P);
  if (ref === undefined) throw new Error('fixture session missing');
  return { reader, index, ref };
}

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'export-collect-'));
  cpSync(FIXTURE_HOME, join(dir, 'home'), { recursive: true });
  const terminal = join(dir, 'home', 'sessions', PROJ, P, 'terminal');
  mkdirSync(terminal, { recursive: true });
  for (let n = 0; n < LOGS; n++) writeFileSync(join(terminal, `call_${String(n)}.log`), 'x'.repeat(LOG_BYTES));
  db = openDashboardDb(join(dir, 'dashboard.db'));
});

afterEach(() => {
  db.close();
  rmSync(dir, { recursive: true, force: true });
});

describe('collectSession snapshot budget', () => {
  it('takes every file when the session fits', () => {
    const collected = collectSession(pick(), db);
    const logs = collected.files.filter((file) => file.path.startsWith('terminal/'));
    expect(logs).toHaveLength(LOGS);
  });

  it('stops at the file that passes the budget, before it reads the traces or the subagents', () => {
    db.close();
    expect(() => collectSession(pick(), db, LOG_BYTES)).toThrow(SnapshotTooLargeError);
    db = openDashboardDb(join(dir, 'dashboard.db'));
  });
});

describe('collectSession transcript', () => {
  // Mutation: the reducer reads the model note as a file → "_1 attachments._" and the note's lines → red.
  it("the app's model note shows in transcript.md as nothing at all", () => {
    const note = modelSwitchNote({ modelId: 'qwen3.5-9b', model: null, contextTokens: null, home: '/Users/dev' });
    const blocks = promptParams(P, 'Model note probe.', [], undefined, note).prompt as object[];
    const lines = blocks.map((content, n) =>
      JSON.stringify({
        timestamp: 1791645000,
        method: 'session/update',
        params: {
          sessionId: P,
          update: { sessionUpdate: 'user_message_chunk', content, _meta: { modelId: 'qwen3.5-9b', promptIndex: 90 } },
          _meta: { eventId: `${P}-${String(500 + n)}`, agentTimestampMs: 1791645000000 + n },
        },
      }),
    );
    appendFileSync(join(dir, 'home', 'sessions', PROJ, P, 'updates.jsonl'), `${lines.join('\n')}\n`);
    const transcript = collectSession(pick(), db).files.find((file) => file.path === 'conversation/transcript.md');
    const text = transcript!.raw;
    const tail = text.slice(text.lastIndexOf('## Message'));
    expect(tail).toContain('Model note probe.');
    expect(tail).not.toContain('attachments');
    expect(text).not.toContain(MODEL_NOTE_MARKER);
    expect(text).not.toContain('You are now qwen3.5-9b');
  });
});

describe('collectSession traces', () => {
  it('unpacks allowlisted residency_deltas onto metrics/traces.jsonl and strips cold_root and rogue keys', async () => {
    const tracesDir = join(dir, 'traces');
    mkdirSync(tracesDir, { recursive: true });
    writeFileSync(
      join(tracesDir, '2026-12-06-4242.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 'trace-moe-1',
        ts: 1791645001000,
        pid: 4242,
        model: 'Qwen4-35B-A3B',
        modelType: 'qwen4_exp',
        outcome: 'ok',
        endpoint: 'messages',
        stream: true,
        dispatch: 'start',
        finishReason: 'stop',
        durationMs: 2500,
        promptTokens: 1200,
        outputTokens: 80,
        clientSession: P,
        clientCall: 'turn',
        clientTurn: 0,
        coldRoot: '/Users/dev/.cache/secret-cold-root',
        expertResidency: 'host-gate',
        expertSlots: 128,
        slotHits: 900,
        slotMisses: 42,
        fillMicros: 18400,
        prefillFillMicros: 61200,
        routeReplays: 7,
        hostTailLayers: 3,
        statePublicationsRefused: 1,
        mtpProposed: 20,
        reasoningClose: 'budget',
        thinkingBudget: 4096,
        thinkingBudgetFrom: 'server',
        thinkingGuard: true,
        outputCap: 8192,
      })}\n${JSON.stringify({
        v: 2,
        traceId: 'trace-dense-2',
        ts: 1791645002000,
        pid: 4242,
        model: 'qwen3.5-9b',
        outcome: 'ok',
        endpoint: 'messages',
        stream: true,
        dispatch: 'continue',
        finishReason: 'stop',
        durationMs: 500,
        clientSession: P,
        clientCall: 'turn',
        clientTurn: 1,
      })}\n`,
    );
    await ingestTraces(db, tracesDir);

    // Also insert a row whose stored residency_deltas carries a rogue key and cold_root to verify unpack allowlisting.
    db.db
      .insert(traces)
      .values({
        traceId: 'trace-tampered-3',
        ts: 1791645003000,
        pid: 4242,
        model: 'Qwen4-35B-A3B',
        modelKey: 'Qwen4-35B-A3B',
        outcome: 'ok',
        clientSession: P,
        clientCall: 'turn',
        clientTurn: 2,
        coldRoot: '/Users/dev/.cache/must-not-export',
        expertResidency: 'rows',
        expertSlots: 64,
        residencyDeltas: JSON.stringify({
          slotMisses: 9,
          cold_root: '/Users/dev/leaked',
          rogueFreeText: 'secret text',
          fillMicros: -5,
        }),
        sourceFile: 'tampered.jsonl',
      })
      .run();

    const collected = collectSession(pick(), db);
    expect(collected.sessionIds).toContain(P);
    const traceFile = collected.files.find((file) => file.path === 'metrics/traces.jsonl');
    expect(traceFile).toBeDefined();
    expect(traceFile!.raw).not.toContain('cold_root');
    expect(traceFile!.raw).not.toContain('residency_deltas');
    expect(traceFile!.raw).not.toContain('source_file');
    expect(traceFile!.raw).not.toContain('rogueFreeText');
    expect(traceFile!.raw).not.toContain('secret-cold-root');

    const rows = traceFile!.raw
      .trimEnd()
      .split('\n')
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(rows).toHaveLength(3);
    expect(rows[0]).toMatchObject({
      trace_id: 'trace-moe-1',
      expert_residency: 'host-gate',
      expert_slots: 128,
      slotHits: 900,
      slotMisses: 42,
      fillMicros: 18400,
      prefillFillMicros: 61200,
      routeReplays: 7,
      hostTailLayers: 3,
      statePublicationsRefused: 1,
      mtpProposed: 20,
      reasoningClose: 'budget',
      thinkingBudget: 4096,
      thinkingBudgetFrom: 'server',
      thinkingGuard: true,
      outputCap: 8192,
    });
    expect(rows[0]).not.toHaveProperty('id');
    expect(rows[0]).not.toHaveProperty('cold_root');
    expect(rows[0]).not.toHaveProperty('source_file');
    expect(rows[0]).not.toHaveProperty('residency_deltas');

    expect(rows[1]).toMatchObject({
      trace_id: 'trace-dense-2',
      expert_residency: null,
      expert_slots: null,
    });
    expect(rows[1]).not.toHaveProperty('residency_deltas');
    expect(rows[1]).not.toHaveProperty('slotMisses');

    expect(rows[2]).toMatchObject({
      trace_id: 'trace-tampered-3',
      expert_residency: 'rows',
      expert_slots: 64,
      slotMisses: 9,
    });
    expect(rows[2]).not.toHaveProperty('cold_root');
    expect(rows[2]).not.toHaveProperty('rogueFreeText');
    expect(rows[2]).not.toHaveProperty('fillMicros');
  });

  it('uses a separate deduplicated cap for sidecar screenshots so heavy screenshots never fail text-only export with 413', () => {
    const shotsDir = join(dir, 'shots');
    const shotA = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.alloc(1_000, 0xaa)]);
    const shotB = Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.alloc(1_000, 0xbb)]);
    writeBrowserShot(shotsDir, P, 'call_dup_1', { mimeType: 'image/jpeg', data: shotA.toString('base64') });
    writeBrowserShot(shotsDir, P, 'call_dup_2', { mimeType: 'image/jpeg', data: shotA.toString('base64') });
    writeBrowserShot(shotsDir, P, 'call_over', { mimeType: 'image/jpeg', data: shotB.toString('base64') });

    const header = formatShotText({ url: 'https://shop.example/', title: 'Shop', width: 800, height: 600 });
    const shotLine = (id: string): string =>
      JSON.stringify({
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            toolCallId: id,
            status: 'completed',
            rawOutput: {
              type: 'MCP',
              server_name: 'mlx_browser',
              tool_name: 'browser_screenshot',
              output: { OkayOutput: `${header}\n[image content will be provided separately]` },
            },
          },
        },
      });
    const updatesPath = join(dir, 'home', 'sessions', PROJ, P, 'updates.jsonl');
    appendFileSync(updatesPath, `\n${shotLine('call_dup_1')}\n${shotLine('call_dup_2')}\n${shotLine('call_over')}\n`);

    const reader = new AgentSessionsReader({
      agentHome: join(dir, 'home'),
      defaultAgentHome: join(dir, 'home'),
      browserShotsDir: shotsDir,
    });
    const index = reader.scan();
    const ref = index.sessions.get(P)!;
    // Sidecar cap allows only 1 distinct 1004-byte shot (not 2), while identical call_dup_2 deduplicates for free!
    const collected = collectSession({ reader, index, ref }, db, 200 * 1024 * 1024, shotA.length + 10);
    const updatesFile = collected.files.find((f) => f.path === 'conversation/updates.jsonl');
    expect(updatesFile).toBeDefined();
    expect(updatesFile!.browserShots?.has('call_dup_1')).toBe(true);
    expect(updatesFile!.browserShots?.has('call_dup_2')).toBe(true);
    expect(updatesFile!.browserShots?.get('call_dup_1')).toBe(updatesFile!.browserShots?.get('call_dup_2'));
    // Second distinct shot exceeded the sidecar cap and was skipped WITHOUT throwing SnapshotTooLargeError!
    expect(updatesFile!.browserShots?.has('call_over')).toBe(false);
  });
});
