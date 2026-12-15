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
    expect(collected.omissions).toContainEqual(
      expect.objectContaining({ reason: 'shot_budget_exceeded', bytes: shotB.length }),
    );
  });

  it('unpacks new trace columns (turnConfig, perfDetail, slot_reason, error_code) and filters rewound traces', async () => {
    const tracesDir = join(dir, 'traces');
    mkdirSync(tracesDir, { recursive: true });
    const tBase = 1791645100000;
    const updatesPath = join(dir, 'home', 'sessions', PROJ, P, 'updates.jsonl');
    // Fixture has 2 user prompts (promptIndex 0 and 1); our appended prompt is ordinal 2.
    appendFileSync(
      updatesPath,
      `\n${[
        JSON.stringify({
          timestamp: Math.floor(tBase / 1000),
          method: 'session/update',
          params: {
            sessionId: P,
            update: {
              sessionUpdate: 'user_message_chunk',
              content: { type: 'text', text: 'rewound prompt' },
              _meta: { promptIndex: 2 },
            },
            _meta: { agentTimestampMs: tBase },
          },
        }),
        JSON.stringify({
          method: '_x.ai/session/update',
          params: {
            sessionId: P,
            update: {
              sessionUpdate: 'rewind_marker',
              target_prompt_index: 2,
              created_at: new Date(tBase + 10_000).toISOString(),
            },
            _meta: { agentTimestampMs: tBase + 10_000 },
          },
        }),
      ].join('\n')}\n`,
    );

    writeFileSync(
      join(tracesDir, '2026-12-06-4242.jsonl'),
      `${[
        JSON.stringify({
          v: 2,
          traceId: 'trace-kept-perf',
          ts: tBase - 20_000,
          startTs: tBase - 21_500,
          firstTokenTs: tBase - 21_100,
          pid: 4242,
          procKey: '1791600000000-4242',
          model: 'qwen3.5-27b',
          outcome: 'ok',
          endpoint: 'messages',
          stream: true,
          dispatch: 'start',
          finishReason: 'stop',
          durationMs: 1200,
          slotReason: 'exclusive',
          setupMs: 12.5,
          decodeElapsedMs: 850,
          memCacheBytes: 1_500_000,
          promptTokens: 500,
          cachedTokens: 320,
          prefixMatchSource: 'ram_state',
          prefixPromptDiverged: 'message',
          prefixDivergeMsgIndex: 2,
          outputTokens: 60,
          clientSession: P,
          clientCall: 'turn',
          clientTurn: 0,
          perfMetrics: true,
          turnConfig: { kvFormat: 'int8', paged: true, modelVariant: '4bit', modelFormat: 'mlx' },
          itlMs: {
            samples: 59,
            mean: 14.2,
            p50: 13.5,
            p95: 22.1,
            p99: 45,
            max: 60,
            stallsOver500Ms: 0,
            topStalls: [{ tokenIndex: 12, ms: 60, offsetMs: 420.5 }],
          },
          ttftPartsMs: { ownPrefill: 150, claimWait: 10, decode: 0, otherPrefill: 0 },
        }),
        JSON.stringify({
          v: 2,
          traceId: 'trace-rewound-dropped',
          ts: tBase + 5_000,
          pid: 4242,
          model: 'qwen3.5-27b',
          outcome: 'error',
          errorCode: 'E_CANCELLED',
          durationMs: 1000,
          clientSession: P,
          clientCall: 'turn',
          clientTurn: 99,
        }),
      ].join('\n')}\n`,
    );
    await ingestTraces(db, tracesDir);

    const collected = collectSession(pick(), db);
    const traceFile = collected.files.find((f) => f.path === 'metrics/traces.jsonl');
    expect(traceFile).toBeDefined();
    expect(traceFile!.raw).not.toContain('trace-rewound-dropped');
    expect(traceFile!.raw).not.toContain('turn_config_json');
    expect(traceFile!.raw).not.toContain('perf_detail_json');
    const parsed = traceFile!.raw
      .trimEnd()
      .split('\n')
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(parsed).toHaveLength(1);
    expect(parsed[0]).toMatchObject({
      trace_id: 'trace-kept-perf',
      proc_key: '1791600000000-4242',
      start_ts: tBase - 21_500,
      first_token_ts: tBase - 21_100,
      prefix_match_source: 'ram_state',
      prefix_prompt_diverged: 'message',
      prefix_diverge_msg_index: 2,
      slot_reason: 'exclusive',
      setup_ms: 12.5,
      decode_elapsed_ms: 850,
      mem_cache_bytes: 1_500_000,
      perf_metrics: 1,
      turnConfig: { kvFormat: 'int8', paged: true, modelVariant: '4bit', modelFormat: 'mlx' },
      perfDetail: {
        itlMs: {
          samples: 59,
          p50: 13.5,
          stallsOver500Ms: 0,
          topStalls: [{ tokenIndex: 12, ms: 60, offsetMs: 420.5 }],
        },
        ttftPartsMs: { ownPrefill: 150, claimWait: 10, decode: 0, otherPrefill: 0 },
      },
    });
  });

  it('collects tool_definitions.json, context_sizes.json, workflows state.json, grandchild meta.json, and backfills turns.json prefill', async () => {
    const sessDir = join(dir, 'home', 'sessions', PROJ, P);
    writeFileSync(join(sessDir, 'tool_definitions.json'), JSON.stringify([{ name: 'bash', description: 'Run shell' }]));
    const ctxDir = join(dir, 'context-sizes');
    mkdirSync(ctxDir, { recursive: true });
    writeFileSync(join(ctxDir, `${P}.json`), JSON.stringify({ v: 1, promptTokens: 500, messages: [] }));
    mkdirSync(join(sessDir, 'workflows', 'run-alpha'), { recursive: true });
    writeFileSync(
      join(sessDir, 'workflows', 'run-alpha', 'state.json'),
      JSON.stringify({ version: 4, state: { run_id: 'run-alpha', revision: 2, status: 'complete' } }),
    );

    // Add a depth-1 child and a depth-2 grandchild with meta.json under the depth-1 child!
    const childId = '01a20000-0000-7000-8000-0000000000c1';
    const grandId = '01a20000-0000-7000-8000-0000000000c2';
    const childDir = join(dir, 'home', 'sessions', PROJ, childId);
    const grandDir = join(dir, 'home', 'sessions', PROJ, grandId);
    mkdirSync(join(sessDir, 'subagents', childId), { recursive: true });
    mkdirSync(join(childDir, 'subagents', grandId), { recursive: true });
    mkdirSync(grandDir, { recursive: true });
    writeFileSync(
      join(childDir, 'summary.json'),
      JSON.stringify({ info: { id: childId, cwd: '/Users/dev/proj' }, session_kind: 'subagent', parent_session_id: P }),
    );
    writeFileSync(join(childDir, 'updates.jsonl'), '\n');
    writeFileSync(
      join(sessDir, 'subagents', childId, 'meta.json'),
      JSON.stringify({ parent_session_id: P, child_session_id: childId, subagent_type: 'explore' }),
    );
    writeFileSync(
      join(grandDir, 'summary.json'),
      JSON.stringify({
        info: { id: grandId, cwd: '/Users/dev/proj' },
        session_kind: 'subagent',
        parent_session_id: childId,
      }),
    );
    writeFileSync(join(grandDir, 'updates.jsonl'), '\n');
    writeFileSync(
      join(childDir, 'subagents', grandId, 'meta.json'),
      JSON.stringify({ parent_session_id: childId, child_session_id: grandId, subagent_type: 'research' }),
    );

    // Add a turn_completed without prefill fields + matching trace with prefillMs/prefillTokens to test backfill!
    const turnTs = 1791645500000;
    appendFileSync(
      join(sessDir, 'updates.jsonl'),
      `\n${[
        JSON.stringify({
          timestamp: Math.floor((turnTs - 2000) / 1000),
          method: 'session/update',
          params: {
            sessionId: P,
            update: {
              sessionUpdate: 'user_message_chunk',
              content: { type: 'text', text: 'backfill me' },
              _meta: { promptIndex: 50 },
            },
            _meta: { agentTimestampMs: turnTs - 2000 },
          },
        }),
        JSON.stringify({
          timestamp: Math.floor(turnTs / 1000),
          method: '_x.ai/session/update',
          params: {
            sessionId: P,
            update: {
              sessionUpdate: 'turn_completed',
              prompt_id: 'prompt-bf',
              elapsed_ms: 2000,
              stop_reason: 'end_turn',
              usage: { inputTokens: 600, outputTokens: 40, cachedReadTokens: 100, reasoningTokens: 0, modelCalls: 1 },
              perf: { ttft_ms: 400, decode_tokens_per_second: 40 },
            },
            _meta: { agentTimestampMs: turnTs },
          },
        }),
      ].join('\n')}\n`,
    );
    db.db
      .insert(traces)
      .values({
        traceId: 'trace-backfill-1',
        ts: turnTs - 200,
        model: 'qwen3.5-9b',
        modelKey: 'qwen3.5-9b',
        outcome: 'ok',
        durationMs: 1200,
        prefillMs: 320,
        prefillTokens: 500,
        clientSession: P,
        clientCall: 'turn',
        clientTurn: 51,
      })
      .run();

    const collected = collectSession(pick(), db, undefined, undefined, { contextSizesDir: ctxDir });
    const paths = new Set(collected.files.map((f) => f.path));
    expect(paths.has('agent/tool_definitions.json')).toBe(true);
    expect(paths.has('agent/context_sizes.json')).toBe(true);
    expect(paths.has('agent/workflows/workflow-1.json')).toBe(true);
    expect(paths.has('agent/workflows/run-alpha.json')).toBe(false);
    expect(collected.files.find((f) => f.path === 'agent/workflows/workflow-1.json')!.raw).toContain('run-alpha');
    expect(paths.has(`subagents/${childId}/meta.json`)).toBe(true);
    expect(paths.has(`subagents/${grandId}/meta.json`)).toBe(true);

    const turnsFile = collected.files.find((f) => f.path === 'metrics/turns.json');
    expect(turnsFile).toBeDefined();
    const parsedTurns = JSON.parse(turnsFile!.raw) as Array<{
      promptId: string;
      prefillMs: number | null;
      prefillTokens: number | null;
      prefillCalls: number | null;
    }>;
    const backfilled = parsedTurns.find((t) => t.promptId === 'prompt-bf');
    expect(backfilled).toBeDefined();
    expect(backfilled!.prefillMs).toBe(320);
    expect(backfilled!.prefillTokens).toBe(500);
    expect(backfilled!.prefillCalls).toBe(1);
  });
});
