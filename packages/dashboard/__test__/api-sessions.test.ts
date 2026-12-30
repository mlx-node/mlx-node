/**
 * The Sessions API end to end: a real runtime (worker thread included) over a
 * temp copy of the grok-session fixtures. Never points at the real ~/.mlx-agent.
 */

import {
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MessageChannel } from 'node:worker_threads';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { AgentSessionsReader } from '../src/agent-sessions/reader.js';
import { DELEGATE_AGENT_NAME, DELEGATE_PROMPT_PREFIX } from '../src/agent-sessions/summary.js';
import { parseUpdates } from '../src/agent-sessions/transcript.js';
import { containedSessionDir, SessionWriteError, validateRenameTitle } from '../src/agent-sessions/writes.js';
import { routeThreadFor } from '../src/api/dispatch.js';
import { withTracePrefill } from '../src/api/handlers/session-prefill.js';
import { browserShotHash, MAX_BROWSER_SHOT_BYTES, writeBrowserShot } from '../src/chat/browser-shots.js';
import { formatShotText } from '../src/chat/browser/result-text.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import { openDashboardDb } from '../src/db/open.js';
import { createRpcClient } from '../src/rpc/client.js';
import { serveRuntimeOverPort } from '../src/rpc/host.js';
import { bindEventTargetPort } from '../src/rpc/port.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import {
  answerLine,
  type EventLine,
  finishedLine,
  modelLine,
  spawnedLine,
  turnLine,
  userLine,
  writeSession,
} from './helpers/agent-session-files.js';
import { createTestClient, type TestClient } from './helpers/api-client.js';
import {
  HIDDEN_TEXT,
  WOKEN_CHILDREN,
  WOKEN_PARENT,
  WOKEN_PROSE,
  wokenChildLines,
  wokenParentLines,
} from './helpers/woken-turn.js';

const FIXTURE_HOME = fileURLToPath(new URL('./fixtures/grok-sessions/home', import.meta.url));
const DAY = 24 * 60 * 60 * 1000;

const id = (n: number) => `01a20000-0000-7000-8000-${n.toString(16).padStart(12, '0')}`;
const P = id(0x0a);
const C1 = id(0x0b);
const C2 = id(0x0c);
const G = id(0x0d);
const F = id(0x10);
const M = id(0x11);
const D = id(0x12);
const GONE = id(0x19);
const PROJ = '%2FUsers%2Fdev%2Fproj';
const WORKTREE = '%2FUsers%2Fdev%2F.mlx-agent%2Fworktrees%2Fproj%2Fsubagent-01a20000-0000-7000-8000-00000000000c';

let base: string;
let home: string;
let runtime: DashboardRuntime;
let api: TestClient;

function setMtimes(dir: string, when: number): void {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    const st = lstatSync(path);
    if (st.isSymbolicLink()) continue;
    if (st.isDirectory()) setMtimes(path, when);
    utimesSync(path, new Date(when), new Date(when));
  }
}

function sessionDir(cwdFolder: string, sid: string): string {
  return join(home, 'sessions', cwdFolder, sid);
}

function readSummary(dir: string): Record<string, unknown> {
  return JSON.parse(readFileSync(join(dir, 'summary.json'), 'utf8')) as Record<string, unknown>;
}

function register(sessionId: string, pid = process.pid): void {
  writeFileSync(
    join(home, 'active_sessions.json'),
    JSON.stringify([{ session_id: sessionId, pid, cwd: '/Users/dev/proj', opened_at: '2026-10-29T03:30:16.660505Z' }]),
  );
}

function touchNow(path: string): void {
  const now = new Date();
  utimesSync(path, now, now);
}

async function json<T>(path: string, init?: Parameters<TestClient['fetch']>[1]): Promise<{ status: number; body: T }> {
  const res = await api.fetch(path, init);
  return { status: res.status, body: (await res.json()) as T };
}

const rename = (sid: string, title: unknown) =>
  json<{ id: string; title: string; error?: string }>(`/api/sessions/${encodeURIComponent(sid)}`, {
    method: 'PATCH',
    body: JSON.stringify({ title }),
  });

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'dash-sessions-'));
  home = join(base, 'agent-home');
  cpSync(FIXTURE_HOME, home, { recursive: true });
  setMtimes(home, Date.now() - DAY);
  runtime = createDashboardRuntime({
    inProcessWorker: true,
    dbPath: ':memory:',
    tracesDir: join(base, 'traces'),
    modelsDir: join(base, 'models'),
    agentHome: home,
    chat: { tempRoots: [], root: join(base, 'chat'), readEndpoint: async () => null, secrets: new MemorySecretStore() },
  });
  api = createTestClient(runtime);
});

afterEach(async () => {
  await runtime.close();
  rmSync(base, { recursive: true, force: true });
});

describe('GET /api/sessions', () => {
  it('lists top-level sessions newest first with the cwd facet', async () => {
    const { status, body } = await json<{ sessions: { id: string; live: boolean }[]; total: number; cwds: string[] }>(
      '/api/sessions',
    );
    expect(status).toBe(200);
    expect(body.sessions.map((s) => s.id)).toEqual([M, P, F]);
    expect(body.sessions.every((s) => !s.live)).toBe(true);
    expect(body.total).toBe(3);
    expect(body.cwds).toEqual(['/Users/dev/other', '/Users/dev/proj']);
  });

  it('lists the Chat home beside the agent home, and tags the rows the Work index names', async () => {
    const chatId = '01c30000-0000-7000-8000-000000000001';
    const T0 = 1_800_000_000_000;
    writeSession(join(base, 'chat', 'chat-agent'), {
      id: chatId,
      cwd: join(base, 'chat', 'chat-workspace'),
      lines: [userLine(T0, 'Hi'), answerLine(T0 + 10, 'Hello')],
    });
    writeFileSync(
      join(base, 'chat', 'conversations.json'),
      JSON.stringify({ version: 1, work: [{ id: P, createdAt: T0 }] }),
    );
    const { body } = await json<{ sessions: { id: string; origin: string }[]; total: number }>('/api/sessions');
    expect(body.total).toBe(4);
    expect(Object.fromEntries(body.sessions.map((s) => [s.id, s.origin]))).toEqual({
      [M]: 'agent',
      [P]: 'work',
      [F]: 'agent',
      [chatId]: 'chat',
    });
    const chatDetail = await json<{ session: { id: string; origin: string }; resumeCommand: string | null }>(
      `/api/sessions/${chatId}`,
    );
    expect(chatDetail.status).toBe(200);
    expect(chatDetail.body.session).toMatchObject({ id: chatId, origin: 'chat' });
    expect(chatDetail.body.resumeCommand).toBeNull();
    const chatTimeline = await json<{ turn: number }>(`/api/sessions/${chatId}/timeline?turn=1`);
    expect(chatTimeline.status).toBe(200);
    const workDetail = await json<{ session: { origin: string }; resumeCommand: string | null }>(`/api/sessions/${P}`);
    expect(workDetail.body.session.origin).toBe('work');
    expect(workDetail.body.resumeCommand).toBe(
      `cd '/Users/dev/proj' && MLX_AGENT_HOME='${home}' mlx agent --resume ${P}`,
    );
    const rows = await runtime.call({ method: 'GET', path: '/api/chat/conversations?mode=chat' });
    expect(rows.ok && (rows.body as { conversations: { id: string }[] }).conversations.map((c) => c.id)).toEqual([
      chatId,
    ]);
    const work = await runtime.call({ method: 'GET', path: '/api/chat/conversations?mode=work' });
    expect(work.ok && (work.body as { conversations: { id: string; mode: string }[] }).conversations).toMatchObject([
      { id: P, mode: 'work' },
    ]);
  });

  it('filters by q and exact cwd, and pages with limit/offset', async () => {
    const ids = async (query: string) =>
      (await json<{ sessions: { id: string }[]; total: number }>(`/api/sessions?${query}`)).body;
    expect((await ids('q=RENAMED')).sessions.map((s) => s.id)).toEqual([M]);
    expect((await ids('q=dev%2Fother')).sessions.map((s) => s.id)).toEqual([M]);
    expect((await ids(`cwd=${encodeURIComponent('/Users/dev/proj')}`)).sessions.map((s) => s.id)).toEqual([P, F]);
    expect((await ids('cwd=%2FUsers%2Fdev')).total).toBe(0);
    const page = await ids('limit=1&offset=1');
    expect(page.sessions.map((s) => s.id)).toEqual([P]);
    expect(page.total).toBe(3);
    expect((await ids('limit=nope&offset=-4')).sessions.map((s) => s.id)).toEqual([M, P, F]);
  });

  it('shows a session whose TUI pid is alive as live', async () => {
    register(P);
    const { body } = await json<{ sessions: { id: string; live: boolean }[] }>('/api/sessions');
    expect(body.sessions.find((s) => s.id === P)!.live).toBe(true);
    expect(body.sessions.find((s) => s.id === M)!.live).toBe(false);
  });

  it('lists mlx delegate sessions (modern and legacy) with origin delegate and serves their detail', async () => {
    const modernId = id(0x4a);
    const legacyId = id(0x4b);
    const modernDir = sessionDir(PROJ, modernId);
    const legacyDir = sessionDir(PROJ, legacyId);
    mkdirSync(modernDir, { recursive: true });
    mkdirSync(legacyDir, { recursive: true });
    writeFileSync(
      join(modernDir, 'summary.json'),
      JSON.stringify({
        info: { id: modernId, cwd: '/Users/dev/proj' },
        session_summary: 'Fix parser edge case',
        created_at: '2026-10-22T10:00:00Z',
        updated_at: '2026-10-22T10:00:00Z',
        num_messages: 3,
        current_model_id: 'Qwen3.8-27B-UD-Q4_K_M',
        agent_name: DELEGATE_AGENT_NAME,
        session_kind: 'headless',
      }),
    );
    writeFileSync(
      join(legacyDir, 'summary.json'),
      JSON.stringify({
        info: { id: legacyId, cwd: '/Users/dev/proj' },
        session_summary: 'Legacy delegated check',
        created_at: '2026-10-21T10:00:00Z',
        updated_at: '2026-10-21T10:00:00Z',
        num_messages: 2,
        current_model_id: 'Qwen3.8-27B-UD-Q4_K_M',
        agent_name: 'grok-build-plan',
        session_kind: 'headless',
      }),
    );
    writeFileSync(join(legacyDir, 'system_prompt.txt'), `${DELEGATE_PROMPT_PREFIX}\nComplete the check.`);
    setMtimes(modernDir, Date.now() - DAY);
    setMtimes(legacyDir, Date.now() - DAY);

    const list = await json<{ sessions: { id: string; origin: string; kind: string | null }[]; total: number }>(
      '/api/sessions',
    );
    expect(list.status).toBe(200);
    expect(list.body.total).toBe(5);
    expect(list.body.sessions.map((s) => [s.id, s.origin])).toEqual([
      [modernId, 'delegate'],
      [legacyId, 'delegate'],
      [M, 'agent'],
      [P, 'agent'],
      [F, 'agent'],
    ]);

    const detail = await json<{
      session: { id: string; origin: string; kind: string | null; agentName: string | null };
      resumeCommand: string | null;
    }>(`/api/sessions/${modernId}`);
    expect(detail.status).toBe(200);
    expect(detail.body.session).toMatchObject({
      id: modernId,
      origin: 'delegate',
      kind: 'headless',
      agentName: DELEGATE_AGENT_NAME,
    });
    expect(detail.body.resumeCommand).toBe(
      `cd '/Users/dev/proj' && MLX_AGENT_HOME='${home}' mlx agent --resume ${modernId}`,
    );
  });
});

describe('GET /api/sessions/:id', () => {
  it('returns the parent with its subagent children and a resume command', async () => {
    const { status, body } = await json<{
      session: { id: string; subagents: { id: string; exists: boolean }[]; parent: unknown };
      transcript: unknown[];
      turns: unknown[];
      resumeCommand: string;
    }>(`/api/sessions/${P}`);
    expect(status).toBe(200);
    expect(body.session.subagents.map((s) => [s.id, s.exists])).toEqual([
      [C1, true],
      [C2, true],
      [GONE, false],
    ]);
    expect(body.session.parent).toBeNull();
    expect(body.transcript.length).toBeGreaterThan(0);
    expect(body.turns).toHaveLength(2);
    // The temp home is not the default one, so the command names it.
    expect(body.resumeCommand).toBe(`cd '/Users/dev/proj' && MLX_AGENT_HOME='${home}' mlx agent --resume ${P}`);
  });

  it('names the absolute home when the dashboard got a relative agent home', async () => {
    const rel = relative(process.cwd(), home);
    expect(rel.startsWith('/')).toBe(false);
    const relRuntime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      tracesDir: join(base, 'traces'),
      modelsDir: join(base, 'models'),
      agentHome: rel,
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        readEndpoint: async () => null,
        secrets: new MemorySecretStore(),
      },
    });
    try {
      expect(relRuntime.agentHome).toBe(home);
      const res = await relRuntime.call({ method: 'GET', path: `/api/sessions/${P}` });
      expect(res.ok ? (res.body as { resumeCommand: string }).resumeCommand : res).toBe(
        `cd '/Users/dev/proj' && MLX_AGENT_HOME='${home}' mlx agent --resume ${P}`,
      );
    } finally {
      await relRuntime.close();
    }
  });

  it('serves hidden subagent children with a link back to the parent', async () => {
    const child = await json<{ session: { kind: string; parent: { id: string; title: string } } }>(
      `/api/sessions/${C1}`,
    );
    expect(child.status).toBe(200);
    expect(child.body.session.kind).toBe('subagent');
    expect(child.body.session.parent).toEqual({ id: P, title: 'Research the project layout' });
    const worktreeChild = await json<{ session: { parent: { id: string } } }>(`/api/sessions/${C2}`);
    expect(worktreeChild.body.session.parent.id).toBe(P);
    const grandchild = await json<{ session: { parent: { id: string } } }>(`/api/sessions/${G}`);
    expect(grandchild.body.session.parent.id).toBe(C1);
  });

  it('404s unknown, ambiguous and traversal ids', async () => {
    for (const path of [`/api/sessions/${id(0x99)}`, `/api/sessions/${D}`, '/api/sessions/..', '/api/sessions/a%2Fb']) {
      expect((await api.fetch(path)).status).toBe(404);
    }
    expect((await api.fetch('/api/sessions/%zz')).status).toBe(400);
  });
});

describe('GET /api/sessions/:id trace prefill fallback', () => {
  const T0 = 1_800_000_000_000;

  type TurnPrefillFields = {
    prefillMs: number | null;
    prefillTokens: number | null;
    prefillCalls: number | null;
    modelCalls: number | null;
    copied?: true;
  };

  type DetailBody = {
    session: { id: string; origin: string };
    turns: TurnPrefillFields[];
  };

  async function writeTraces(
    records: readonly Record<string, unknown>[],
    file = '2026-10-10-1.jsonl',
  ): Promise<string> {
    const dir = join(base, 'traces');
    mkdirSync(dir, { recursive: true });
    const path = join(dir, file);
    writeFileSync(path, `${records.map((r) => JSON.stringify(r)).join('\n')}\n`);
    const res = await api.fetch('/api/ingest', { method: 'POST' });
    expect(res.status).toBe(200);
    return path;
  }

  function traceRow(
    traceId: string,
    clientSession: string,
    ts: number,
    extra: Record<string, unknown> = {},
  ): Record<string, unknown> {
    return {
      v: 2,
      traceId,
      ts,
      model: 'qwen3_5',
      outcome: 'ok',
      clientSession,
      clientCall: 'turn',
      durationMs: 200,
      prefillMs: 50,
      prefillTokens: 400,
      ...extra,
    };
  }

  function richTurnLine(
    at: number,
    elapsedMs: number,
    extra: { modelCalls?: number; perf?: Record<string, unknown> } = {},
  ): EventLine {
    return {
      at,
      xai: true,
      update: {
        sessionUpdate: 'turn_completed',
        prompt_id: `p${String(at)}`,
        stop_reason: 'end_turn',
        elapsed_ms: elapsedMs,
        usage: {
          inputTokens: 1_000,
          outputTokens: 100,
          ...(extra.modelCalls === undefined ? {} : { modelCalls: extra.modelCalls }),
        },
        ...(extra.perf === undefined ? {} : { perf: extra.perf }),
      },
    };
  }

  const getDetail = (sid: string) => json<DetailBody>(`/api/sessions/${encodeURIComponent(sid)}`);

  it('fills prefill for agent, work and chat sessions, including multi-call and subagent turns', async () => {
    const agentSid = id(0x61);
    const childSid = id(0x62);
    const workSid = id(0x63);
    const chatSid = id(0x64);

    writeSession(home, {
      id: agentSid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'Multi-call turn', 0),
        answerLine(T0 + 500, 'Working'),
        richTurnLine(T0 + 2_000, 2_000, { modelCalls: 3 }),
        userLine(T0 + 10_000, 'Parent with subagent', 1),
        spawnedLine(T0 + 10_500, childSid, 'helper'),
        finishedLine(T0 + 13_000, childSid),
        answerLine(T0 + 14_500, 'Done'),
        richTurnLine(T0 + 15_000, 5_000, { modelCalls: 5 }),
      ],
    });
    writeSession(home, {
      id: workSid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0 + 20_000, 'Work prompt', 0),
        answerLine(T0 + 20_500, 'Ok'),
        richTurnLine(T0 + 21_000, 1_000, { modelCalls: 1 }),
      ],
    });
    writeSession(join(base, 'chat', 'chat-agent'), {
      id: chatSid,
      cwd: join(base, 'chat', 'chat-workspace'),
      lines: [
        userLine(T0 + 30_000, 'Chat prompt', 0),
        answerLine(T0 + 30_500, 'Hi'),
        richTurnLine(T0 + 31_000, 1_000, { modelCalls: 1 }),
      ],
    });
    writeFileSync(
      join(base, 'chat', 'conversations.json'),
      JSON.stringify({ version: 1, work: [{ id: workSid, createdAt: T0 + 20_000 }] }),
    );

    await writeTraces([
      // Agent turn 1 (promptIndex 0 -> clientTurn 1): 3 measured calls.
      traceRow('a1-1', agentSid, T0 + 400, { prefillMs: 120, prefillTokens: 1_000, clientTurn: 1 }),
      traceRow('a1-2', agentSid, T0 + 1_100, { prefillMs: 30, prefillTokens: 200, clientTurn: 1 }),
      traceRow('a1-3', agentSid, T0 + 1_900, { prefillMs: 50, prefillTokens: 300, clientTurn: 1 }),
      // Agent turn 2 (promptIndex 1 -> clientTurn 2): 2 measured parent calls + 1 unmeasured + 2 subagent calls.
      traceRow('a2-1', agentSid, T0 + 10_300, { prefillMs: 80, prefillTokens: 600, clientTurn: 2 }),
      traceRow('a2-unmeasured', agentSid, T0 + 11_000, { prefillMs: 0, prefillTokens: 0, clientTurn: 2 }),
      traceRow('child-1', childSid, T0 + 11_500, { prefillMs: 300, prefillTokens: 3_000, clientTurn: 1 }),
      traceRow('child-2', childSid, T0 + 12_500, { prefillMs: 250, prefillTokens: 2_500, clientTurn: 1 }),
      traceRow('a2-2', agentSid, T0 + 14_200, { prefillMs: 40, prefillTokens: 250, clientTurn: 2 }),
      // Work session.
      traceRow('w1', workSid, T0 + 20_600, { prefillMs: 75, prefillTokens: 512, clientTurn: 1 }),
      // Chat session.
      traceRow('c1', chatSid, T0 + 30_600, { prefillMs: 60, prefillTokens: 768, clientTurn: 1 }),
    ]);

    const agent = await getDetail(agentSid);
    expect(agent.status).toBe(200);
    expect(agent.body.session.origin).toBe('agent');
    expect(agent.body.turns).toMatchObject([
      { prefillMs: 200, prefillTokens: 1_500, prefillCalls: 3, modelCalls: 3 },
      { prefillMs: 120, prefillTokens: 850, prefillCalls: 2, modelCalls: 5 },
    ]);

    const work = await getDetail(workSid);
    expect(work.status).toBe(200);
    expect(work.body.session.origin).toBe('work');
    expect(work.body.turns).toMatchObject([{ prefillMs: 75, prefillTokens: 512, prefillCalls: 1, modelCalls: 1 }]);

    const chat = await getDetail(chatSid);
    expect(chat.status).toBe(200);
    expect(chat.body.session.origin).toBe('chat');
    expect(chat.body.turns).toMatchObject([{ prefillMs: 60, prefillTokens: 768, prefillCalls: 1, modelCalls: 1 }]);
  });

  it('preserves updates.jsonl prefill and reserves its window so neighbors cannot steal traces', async () => {
    const sid = id(0x65);
    writeSession(home, {
      id: sid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'Already measured', 0),
        answerLine(T0 + 500, 'First'),
        richTurnLine(T0 + 1_000, 1_000, {
          modelCalls: 2,
          perf: { prefill_ms: 99, prefill_tokens: 999, prefill_calls: 2 },
        }),
        // Turn 2 starts right on Turn 1's end boundary.
        userLine(T0 + 1_000, 'Needs fallback', 1),
        answerLine(T0 + 1_800, 'Second'),
        richTurnLine(T0 + 2_000, 1_000, { modelCalls: 1 }),
      ],
    });
    await writeTraces([
      traceRow('t1-a', sid, T0 + 500, { prefillMs: 10, prefillTokens: 100, clientTurn: 1 }),
      // Exactly at the shared boundary T0 + 1_000: belongs to Turn 1 and must stay reserved.
      traceRow('t1-edge', sid, T0 + 1_000, { prefillMs: 20, prefillTokens: 200, clientTurn: 1 }),
      traceRow('t2-a', sid, T0 + 1_600, { prefillMs: 45, prefillTokens: 450, clientTurn: 2 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { prefillMs: 99, prefillTokens: 999, prefillCalls: 2 },
      { prefillMs: 45, prefillTokens: 450, prefillCalls: 1 },
    ]);
  });

  it('counts only surviving traces after a rewind with reused client_turn', async () => {
    const sid = id(0x66);
    writeSession(home, {
      id: sid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'Turn zero', 0),
        answerLine(T0 + 500, 'Ok'),
        richTurnLine(T0 + 1_000, 1_000, { modelCalls: 1 }),
        // Rewound attempt at promptIndex 1 (dropped by filterRewindLines).
        userLine(T0 + 2_000, 'Bad turn one', 1),
        answerLine(T0 + 2_500, 'Wrong'),
        richTurnLine(T0 + 3_000, 1_000, { modelCalls: 2 }),
        { at: T0 + 3_500, xai: true, update: { sessionUpdate: 'rewind_marker', target_prompt_index: 1 } },
        // Surviving attempt at promptIndex 1.
        userLine(T0 + 5_000, 'Good turn one', 1),
        answerLine(T0 + 5_500, 'Right'),
        richTurnLine(T0 + 6_000, 1_000, { modelCalls: 1 }),
      ],
    });
    await writeTraces([
      traceRow('rw-0', sid, T0 + 500, { prefillMs: 30, prefillTokens: 300, clientTurn: 1 }),
      // Traces from the rewound turn with clientTurn = 2 (promptIndex = 1).
      traceRow('rw-old-1', sid, T0 + 2_400, { prefillMs: 500, prefillTokens: 5_000, clientTurn: 2 }),
      traceRow('rw-old-2', sid, T0 + 2_800, { prefillMs: 400, prefillTokens: 4_000, clientTurn: 2 }),
      // Surviving trace with the same clientTurn = 2.
      traceRow('rw-new-1', sid, T0 + 5_600, { prefillMs: 70, prefillTokens: 700, clientTurn: 2 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { prefillMs: 30, prefillTokens: 300, prefillCalls: 1 },
      { prefillMs: 70, prefillTokens: 700, prefillCalls: 1 },
    ]);
  });

  it('never bleeds traces across back-to-back turns separated by 5 ms', async () => {
    const sid = id(0x67);
    writeSession(home, {
      id: sid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'Fast one', 0),
        answerLine(T0 + 900, 'A'),
        richTurnLine(T0 + 1_000, 1_000, { modelCalls: 1 }),
        userLine(T0 + 1_005, 'Fast two', 1),
        answerLine(T0 + 1_900, 'B'),
        richTurnLine(T0 + 2_000, 995, { modelCalls: 1 }),
      ],
    });
    await writeTraces([
      traceRow('b2b-1', sid, T0 + 998, { durationMs: 100, prefillMs: 25, prefillTokens: 250, clientTurn: 1 }),
      // Lands 6 ms after Turn 1 ended (after Turn 2 started at T0 + 1_005): exact Turn 1 gets no slack.
      traceRow('b2b-2', sid, T0 + 1_006, { durationMs: 1, prefillMs: 40, prefillTokens: 400, clientTurn: 2 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { prefillMs: 25, prefillTokens: 250, prefillCalls: 1 },
      { prefillMs: 40, prefillTokens: 400, prefillCalls: 1 },
    ]);
  });

  it('matches turns accurately when host turns shift turn index relative to client_turn', async () => {
    const sid = id(0x68);
    writeSession(home, {
      id: sid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'First', 0),
        answerLine(T0 + 500, 'Answer 1'),
        richTurnLine(T0 + 1_000, 1_000, { modelCalls: 1 }),
        // Host turn (/context): no promptIndex, no model call.
        {
          at: T0 + 2_000,
          update: {
            sessionUpdate: 'user_message_chunk',
            content: { type: 'text', text: '/context' },
            _meta: { hostTurn: true },
          },
        },
        {
          at: T0 + 2_020,
          update: {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: 'Context summary' },
            _meta: { hostTurn: true },
          },
        },
        richTurnLine(T0 + 2_050, 50),
        // Second real prompt: turns[2], promptIndex 1 -> server clientTurn is 2.
        userLine(T0 + 4_000, 'Second', 1),
        answerLine(T0 + 4_500, 'Answer 2'),
        richTurnLine(T0 + 5_000, 1_000, { modelCalls: 1 }),
      ],
    });
    await writeTraces([
      traceRow('host-0', sid, T0 + 500, { prefillMs: 20, prefillTokens: 200, clientTurn: 1 }),
      traceRow('host-1', sid, T0 + 4_500, { prefillMs: 85, prefillTokens: 850, clientTurn: 2 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { prefillMs: 20, prefillTokens: 200, prefillCalls: 1 },
      { prefillMs: null, prefillTokens: null, prefillCalls: null },
      { prefillMs: 85, prefillTokens: 850, prefillCalls: 1 },
    ]);
  });

  it('excludes non-ok traces, compact/side calls, other sessions, and copied turns', async () => {
    const parentSid = id(0x69);
    const childSid = id(0x6a);
    const priorAttemptSid = id(0x6b);
    const otherSid = id(0x6c);

    writeSession(home, { id: parentSid, cwd: '/Users/dev/proj', lines: [] });
    const childDir = writeSession(home, {
      id: childSid,
      cwd: '/Users/dev/proj',
      lines: null,
      parent: { id: parentSid, status: 'completed', description: 'resumed child' },
    });
    const env = (at: number, xai: boolean, eventId: string, update: Record<string, unknown>) =>
      JSON.stringify({
        timestamp: Math.floor(at / 1000),
        method: xai ? '_x.ai/session/update' : 'session/update',
        params: { sessionId: childSid, update, _meta: { agentTimestampMs: at, eventId } },
      });
    writeFileSync(
      join(childDir, 'updates.jsonl'),
      `${[
        // Turn 0: copied from prior attempt (eventId starts with priorAttemptSid-).
        env(T0, false, `${priorAttemptSid}-1`, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Copied prompt' },
          _meta: { promptIndex: 0 },
        }),
        env(T0 + 1_000, true, `${priorAttemptSid}-2`, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'p-copied',
          stop_reason: 'end_turn',
          elapsed_ms: 1_000,
          usage: { inputTokens: 500, outputTokens: 50, modelCalls: 1 },
        }),
        // Turn 1: child's own turn.
        env(T0 + 2_000, false, `${childSid}-3`, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Own prompt' },
          _meta: { promptIndex: 1 },
        }),
        env(T0 + 4_000, true, `${childSid}-4`, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'p-own',
          stop_reason: 'end_turn',
          elapsed_ms: 2_000,
          usage: { inputTokens: 800, outputTokens: 80, modelCalls: 1 },
        }),
      ].join('\n')}\n`,
    );

    await writeTraces([
      // Inside copied Turn 0: must be skipped because copied === true.
      traceRow('ex-copied', childSid, T0 + 500, { prefillMs: 99, prefillTokens: 990 }),
      // Inside Turn 1, all excluded except ex-valid.
      traceRow('ex-error', childSid, T0 + 2_200, { outcome: 'error', prefillMs: 11, prefillTokens: 110 }),
      traceRow('ex-cancelled', childSid, T0 + 2_400, { outcome: 'cancelled', prefillMs: 22, prefillTokens: 220 }),
      traceRow('ex-compact', childSid, T0 + 2_600, { clientCall: 'compact', prefillMs: 33, prefillTokens: 330 }),
      traceRow('ex-side', childSid, T0 + 2_800, { clientCall: 'side', prefillMs: 44, prefillTokens: 440 }),
      traceRow('ex-other', otherSid, T0 + 3_000, { prefillMs: 66, prefillTokens: 660 }),
      traceRow('ex-unmeasured', childSid, T0 + 3_200, { prefillMs: 0, prefillTokens: 0 }),
      traceRow('ex-valid', childSid, T0 + 3_500, { prefillMs: 55, prefillTokens: 550 }),
    ]);

    const { status, body } = await getDetail(childSid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { copied: true, prefillMs: null, prefillTokens: null, prefillCalls: null },
      { prefillMs: 55, prefillTokens: 550, prefillCalls: 1 },
    ]);
  });

  it('matches legacy 1-second floored turn_completed timestamps within the floored second and rejects traces past it', async () => {
    const sid = id(0x6d);
    const dir = writeSession(home, { id: sid, cwd: '/Users/dev/proj', lines: null });
    const legacy = (secs: number, xai: boolean, update: Record<string, unknown>) =>
      JSON.stringify({
        timestamp: secs,
        method: xai ? '_x.ai/session/update' : 'session/update',
        params: { sessionId: sid, update },
      });
    const S0 = T0 / 1000;
    writeFileSync(
      join(dir, 'updates.jsonl'),
      `${[
        legacy(S0, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Legacy 1' },
          _meta: { promptIndex: 0 },
        }),
        legacy(S0 + 1, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'leg-1',
          stop_reason: 'end_turn',
          elapsed_ms: 1_000,
          usage: { inputTokens: 500, outputTokens: 50, modelCalls: 1 },
        }),
        legacy(S0 + 5, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Legacy 2' },
          _meta: { promptIndex: 1 },
        }),
        legacy(S0 + 6, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'leg-2',
          stop_reason: 'end_turn',
          elapsed_ms: 1_000,
          usage: { inputTokens: 600, outputTokens: 60, modelCalls: 1 },
        }),
      ].join('\n')}\n`,
    );

    await writeTraces([
      // 300 ms into Turn 1's floored end second [T0 + 1_000, T0 + 1_999] -> matched.
      traceRow('leg-ok-1', sid, T0 + 1_300, { durationMs: 500, prefillMs: 65, prefillTokens: 650, clientTurn: 1 }),
      // Past Turn 1's floored end second (T0 + 2_200 > T0 + 1_999) -> rejected.
      traceRow('leg-past-1', sid, T0 + 2_200, {
        durationMs: 200,
        prefillMs: 99,
        prefillTokens: 990,
        clientTurn: 1,
      }),
      // 400 ms into Turn 2's floored end second [T0 + 6_000, T0 + 6_999] -> matched.
      traceRow('leg-ok-2', sid, T0 + 6_400, { durationMs: 600, prefillMs: 80, prefillTokens: 800, clientTurn: 2 }),
      // 1_200 ms after Turn 2 floored end (> 999 ms) -> rejected even though started <= T0 + 6_000.
      traceRow('leg-past-slack', sid, T0 + 7_200, {
        durationMs: 1_500,
        prefillMs: 111,
        prefillTokens: 1_110,
        clientTurn: 2,
      }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { prefillMs: 65, prefillTokens: 650, prefillCalls: 1 },
      { prefillMs: 80, prefillTokens: 800, prefillCalls: 1 },
    ]);
  });

  it('does not mutate AgentSessionsReader cached TurnMetric objects', async () => {
    const sid = id(0x6e);
    writeSession(home, {
      id: sid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'Cache test', 0),
        answerLine(T0 + 500, 'Reply'),
        richTurnLine(T0 + 1_000, 1_000, { modelCalls: 1 }),
      ],
    });
    const traceFile = await writeTraces([
      traceRow('cache-1', sid, T0 + 600, { prefillMs: 42, prefillTokens: 420, clientTurn: 1 }),
    ]);

    // End-to-end via runtime: first call populates cache & enriches from SQLite.
    const first = await getDetail(sid);
    expect(first.status).toBe(200);
    expect(first.body.turns).toMatchObject([{ prefillMs: 42, prefillTokens: 420, prefillCalls: 1 }]);

    // Remove traces from SQLite without modifying updates.jsonl (reader cache stays warm).
    rmSync(traceFile);
    expect((await api.fetch('/api/ingest', { method: 'POST' })).status).toBe(200);

    const second = await getDetail(sid);
    expect(second.status).toBe(200);
    expect(second.body.turns).toMatchObject([{ prefillMs: null, prefillTokens: null, prefillCalls: null }]);

    // Direct reader + SQLite check: verify cached TurnMetric reference itself stays untouched.
    const dash = openDashboardDb(':memory:');
    try {
      dash.sqlite
        .prepare(
          `INSERT INTO traces (trace_id, client_session, client_call, client_turn, ts, model_key, outcome, duration_ms, prefill_ms, prefill_tokens)
           VALUES (?, ?, 'turn', 1, ?, 'qwen3_5', 'ok', 200, 42, 420)`,
        )
        .run('direct-1', sid, T0 + 600);
      const reader = new AgentSessionsReader({ agentHome: home });
      const cached = reader.detail(sid)!;
      const enriched = withTracePrefill(dash.sqlite, cached);
      expect(enriched.turns).not.toBe(cached.turns);
      expect(enriched.turns[0]).not.toBe(cached.turns[0]);
      expect(enriched.turns[0]).toMatchObject({ prefillMs: 42, prefillTokens: 420, prefillCalls: 1 });
      expect(cached.turns[0]).toMatchObject({ prefillMs: null, prefillTokens: null, prefillCalls: null });

      dash.sqlite.exec('DELETE FROM traces');
      const afterDelete = withTracePrefill(dash.sqlite, reader.detail(sid)!);
      expect(afterDelete.turns[0]).toMatchObject({ prefillMs: null, prefillTokens: null, prefillCalls: null });
    } finally {
      dash.close();
    }
  });

  it('caps last-turn slack at an open trailing turn and ignores subagent timestamps when finding window start', async () => {
    const sid = id(0x6f);
    const childSid = id(0x70);
    writeSession(home, {
      id: sid,
      cwd: '/Users/dev/proj',
      lines: [
        // A pre-turn subagent line before a work-only turn must NOT widen turn 1's window backward.
        spawnedLine(T0, childSid, 'earlier-child'),
        answerLine(T0 + 5_000, 'Late reply'),
        richTurnLine(T0 + 6_000, 1_000, { modelCalls: 1 }),
        // Trailing open turn starting 200 ms after Turn 1 ended: caps Turn 1's slack at T0 + 6_199.
        userLine(T0 + 6_200, 'Still running', 1),
      ],
    });
    await writeTraces([
      // Inside pre-work subagent gap [T0, T0 + 5_000): must NOT be pulled into Turn 1.
      traceRow('gap-trace', sid, T0 + 2_000, { prefillMs: 999, prefillTokens: 9_999, clientTurn: 0 }),
      // Inside Turn 1 [T0 + 5_000, T0 + 6_000]: matched.
      traceRow('turn1-trace', sid, T0 + 5_500, { prefillMs: 35, prefillTokens: 350, clientTurn: 1 }),
      // After open turn started (T0 + 6_250 >= T0 + 6_200): belongs to open turn, must NOT be stolen by Turn 1.
      traceRow('open-trace', sid, T0 + 6_250, {
        durationMs: 400,
        prefillMs: 77,
        prefillTokens: 770,
        clientTurn: 2,
      }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([{ prefillMs: 35, prefillTokens: 350, prefillCalls: 1 }]);
  });

  it('filters mismatched client_turn by promptIndex and leaves untagged mixed client_turn turns unset', async () => {
    const taggedSid = id(0x71);
    writeSession(home, {
      id: taggedSid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'Wide turn', 0),
        answerLine(T0 + 4_000, 'Done'),
        richTurnLine(T0 + 5_000, 5_000, { modelCalls: 2 }),
      ],
    });
    const untaggedSid = id(0x72);
    writeSession(home, {
      id: untaggedSid,
      cwd: '/Users/dev/proj',
      lines: [
        { at: T0, update: { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'Untagged' } } },
        answerLine(T0 + 4_000, 'Done'),
        richTurnLine(T0 + 5_000, 5_000, { modelCalls: 3 }),
      ],
    });
    await writeTraces([
      // Tagged turn expects clientTurn = 1 (promptIndex 0 + 1); clientTurn = 2 does not match.
      traceRow('mix-old', taggedSid, T0 + 1_000, { prefillMs: 90, prefillTokens: 900, clientTurn: 2 }),
      traceRow('mix-new-1', taggedSid, T0 + 3_000, { prefillMs: 40, prefillTokens: 400, clientTurn: 1 }),
      traceRow('mix-new-2', taggedSid, T0 + 4_500, { prefillMs: 60, prefillTokens: 600, clientTurn: 1 }),
      // Untagged turn has no expectedClientTurn; mixed clientTurn values (1 and 2) must be rejected as ambiguous.
      traceRow('untagged-1', untaggedSid, T0 + 1_000, { prefillMs: 40, prefillTokens: 400, clientTurn: 1 }),
      traceRow('untagged-2', untaggedSid, T0 + 3_000, { prefillMs: 60, prefillTokens: 600, clientTurn: 2 }),
    ]);

    const tagged = await getDetail(taggedSid);
    expect(tagged.status).toBe(200);
    expect(tagged.body.turns).toMatchObject([{ prefillMs: 100, prefillTokens: 1_000, prefillCalls: 2 }]);

    const untagged = await getDetail(untaggedSid);
    expect(untagged.status).toBe(200);
    expect(untagged.body.turns).toMatchObject([{ prefillMs: null, prefillTokens: null, prefillCalls: null }]);
  });

  it('disambiguates adjacent legacy floored turns in the same second via promptIndex and client_turn', async () => {
    const sid = id(0x73);
    const dir = writeSession(home, { id: sid, cwd: '/Users/dev/proj', lines: null });
    const legacy = (secs: number, xai: boolean, update: Record<string, unknown>) =>
      JSON.stringify({
        timestamp: secs,
        method: xai ? '_x.ai/session/update' : 'session/update',
        params: { sessionId: sid, update },
      });
    const S = 1_700_000_010;
    const MS = S * 1000;
    writeFileSync(
      join(dir, 'updates.jsonl'),
      `${[
        legacy(S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'First in second' },
          _meta: { promptIndex: 0 },
        }),
        legacy(S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'adj-1',
          stop_reason: 'end_turn',
          elapsed_ms: 400,
          usage: { inputTokens: 500, outputTokens: 50, modelCalls: 1 },
        }),
        legacy(S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Second in same second' },
          _meta: { promptIndex: 1 },
        }),
        legacy(S + 2, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'adj-2',
          stop_reason: 'end_turn',
          elapsed_ms: 1_500,
          usage: { inputTokens: 600, outputTokens: 60, modelCalls: 1 },
        }),
      ].join('\n')}\n`,
    );

    await writeTraces([
      traceRow('adj-t1', sid, MS + 350, { durationMs: 200, prefillMs: 45, prefillTokens: 450, clientTurn: 1 }),
      traceRow('adj-t2', sid, MS + 1_900, { durationMs: 200, prefillMs: 85, prefillTokens: 850, clientTurn: 2 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { prefillMs: 45, prefillTokens: 450, prefillCalls: 1 },
      { prefillMs: 85, prefillTokens: 850, prefillCalls: 1 },
    ]);
  });

  it('leaves both adjacent legacy floored turns in the same second unset when promptIndex/client_turn are absent', async () => {
    const sid = id(0x74);
    const dir = writeSession(home, { id: sid, cwd: '/Users/dev/proj', lines: null });
    const legacy = (secs: number, xai: boolean, update: Record<string, unknown>) =>
      JSON.stringify({
        timestamp: secs,
        method: xai ? '_x.ai/session/update' : 'session/update',
        params: { sessionId: sid, update },
      });
    const S = 1_700_000_010;
    const MS = S * 1000;
    writeFileSync(
      join(dir, 'updates.jsonl'),
      `${[
        legacy(S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'First untagged' },
        }),
        legacy(S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'amb-1',
          stop_reason: 'end_turn',
          elapsed_ms: 400,
          usage: { inputTokens: 500, outputTokens: 50, modelCalls: 1 },
        }),
        legacy(S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Second untagged' },
        }),
        legacy(S + 2, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'amb-2',
          stop_reason: 'end_turn',
          elapsed_ms: 1_500,
          usage: { inputTokens: 600, outputTokens: 60, modelCalls: 1 },
        }),
      ].join('\n')}\n`,
    );

    await writeTraces([
      // Inside the overlapping floored second [MS, MS + 999] with no clientTurn -> plausible for both turns.
      traceRow('amb-t1', sid, MS + 350, { durationMs: 200, prefillMs: 45, prefillTokens: 450 }),
      traceRow('amb-t2', sid, MS + 1_900, { durationMs: 200, prefillMs: 85, prefillTokens: 850 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { prefillMs: null, prefillTokens: null, prefillCalls: null },
      { prefillMs: null, prefillTokens: null, prefillCalls: null },
    ]);
  });

  it('matches a single subsecond legacy floored turn cleanly', async () => {
    const sid = id(0x75);
    const dir = writeSession(home, { id: sid, cwd: '/Users/dev/proj', lines: null });
    const legacy = (secs: number, xai: boolean, update: Record<string, unknown>) =>
      JSON.stringify({
        timestamp: secs,
        method: xai ? '_x.ai/session/update' : 'session/update',
        params: { sessionId: sid, update },
      });
    const S = 1_700_000_010;
    const MS = S * 1000;
    writeFileSync(
      join(dir, 'updates.jsonl'),
      `${[
        legacy(S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Fast legacy turn' },
          _meta: { promptIndex: 0 },
        }),
        legacy(S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'sub-1',
          stop_reason: 'end_turn',
          elapsed_ms: 500,
          usage: { inputTokens: 400, outputTokens: 40, modelCalls: 1 },
        }),
      ].join('\n')}\n`,
    );

    await writeTraces([
      // Started at MS + 150 and finished at MS + 550 (durationMs = 400) inside floored second S.
      traceRow('sub-t1', sid, MS + 550, { durationMs: 400, prefillMs: 60, prefillTokens: 600, clientTurn: 1 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([{ prefillMs: 60, prefillTokens: 600, prefillCalls: 1 }]);
  });

  it('leaves prefill unset when a rewind in the same floored second reuses the same promptIndex', async () => {
    const sid = id(0x76);
    const dir = writeSession(home, { id: sid, cwd: '/Users/dev/proj', lines: null });
    const legacy = (secs: number, xai: boolean, update: Record<string, unknown>) =>
      JSON.stringify({
        timestamp: secs,
        method: xai ? '_x.ai/session/update' : 'session/update',
        params: { sessionId: sid, update },
      });
    const S = 1_700_000_010;
    const MS = S * 1000;
    writeFileSync(
      join(dir, 'updates.jsonl'),
      `${[
        // Dropped attempt at promptIndex 0 in floored second S.
        legacy(S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Dropped attempt' },
          _meta: { promptIndex: 0 },
        }),
        legacy(S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'rw-drop',
          stop_reason: 'end_turn',
          elapsed_ms: 250,
          usage: { inputTokens: 300, outputTokens: 30, modelCalls: 1 },
        }),
        legacy(S, true, { sessionUpdate: 'rewind_marker', target_prompt_index: 0 }),
        // Surviving attempt reusing promptIndex 0 in the same floored second S.
        legacy(S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Surviving attempt' },
          _meta: { promptIndex: 0 },
        }),
        legacy(S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'rw-keep',
          stop_reason: 'end_turn',
          elapsed_ms: 250,
          usage: { inputTokens: 350, outputTokens: 35, modelCalls: 1 },
        }),
      ].join('\n')}\n`,
    );

    await writeTraces([
      traceRow('rw-same-drop', sid, MS + 250, { durationMs: 150, prefillMs: 30, prefillTokens: 300, clientTurn: 1 }),
      traceRow('rw-same-keep', sid, MS + 750, { durationMs: 150, prefillMs: 50, prefillTokens: 500, clientTurn: 1 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([{ prefillMs: null, prefillTokens: null, prefillCalls: null }]);
  });

  it('returns 200 and enriches valid turns when SQLite contains an unsafe int64 trace row or fails', async () => {
    const sid = id(0x77);
    writeSession(home, {
      id: sid,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'Valid turn', 0),
        answerLine(T0 + 500, 'Ok'),
        richTurnLine(T0 + 1_000, 1_000, { modelCalls: 1 }),
        userLine(T0 + 5_000, 'Malformed row turn', 1),
        answerLine(T0 + 5_500, 'Still ok'),
        richTurnLine(T0 + 6_000, 1_000, { modelCalls: 1 }),
      ],
    });

    const dbPath = join(base, 'malformed-traces.db');
    const seed = openDashboardDb(dbPath);
    try {
      seed.sqlite
        .prepare(
          `INSERT INTO traces (trace_id, client_session, client_call, client_turn, ts, model_key, outcome, duration_ms, prefill_ms, prefill_tokens)
           VALUES (?, ?, 'turn', 1, ?, 'qwen3_5', 'ok', 200, 55, 550)`,
        )
        .run('valid-row', sid, T0 + 600);
      // Unsafe 64-bit integer (> Number.MAX_SAFE_INTEGER) that throws in node:sqlite if materialized unfiltered.
      seed.sqlite
        .prepare(
          `INSERT INTO traces (trace_id, client_session, client_call, client_turn, ts, model_key, outcome, duration_ms, prefill_ms, prefill_tokens)
           VALUES (?, ?, 'turn', 2, ?, 'qwen3_5', 'ok', 200, 75, 9223372036854775807)`,
        )
        .run('unsafe-int64-row', sid, T0 + 5_600);
    } finally {
      seed.close();
    }

    const fileRuntime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath,
      tracesDir: join(base, 'traces-malformed'),
      modelsDir: join(base, 'models'),
      agentHome: home,
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        readEndpoint: async () => null,
        secrets: new MemorySecretStore(),
      },
    });
    try {
      const client = createTestClient(fileRuntime);
      const res = await client.fetch(`/api/sessions/${encodeURIComponent(sid)}`);
      expect(res.status).toBe(200);
      const body = (await res.json()) as DetailBody & { transcript: unknown[] };
      expect(body.transcript.length).toBeGreaterThan(0);
      expect(body.turns).toMatchObject([
        { prefillMs: 55, prefillTokens: 550, prefillCalls: 1 },
        { prefillMs: null, prefillTokens: null, prefillCalls: null },
      ]);
    } finally {
      await fileRuntime.close();
    }

    // Also verify SQLite statement errors fail open and return the session detail intact.
    const broken = openDashboardDb(':memory:');
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      broken.sqlite.exec('DROP TABLE traces');
      const reader = new AgentSessionsReader({ agentHome: home });
      const detail = reader.detail(sid)!;
      expect(withTracePrefill(broken.sqlite, detail)).toBe(detail);
      expect(warn).toHaveBeenCalledTimes(1);
    } finally {
      warn.mockRestore();
      broken.close();
    }
  });

  it('does not transfer prefill from an unfinished prompt missing turn_completed to the next completed turn', async () => {
    const sid = id(0x78);
    writeSession(home, {
      id: sid,
      cwd: '/Users/dev/proj',
      lines: [
        // Prompt 0 runs and exits without writing turn_completed.
        userLine(T0, 'Crashed prompt', 0),
        answerLine(T0 + 400, 'Partial'),
        // Prompt 1 completes in the same turnWindows window, with no measured trace of its own.
        userLine(T0 + 2_000, 'Completed prompt', 1),
        answerLine(T0 + 2_500, 'Done'),
        richTurnLine(T0 + 3_000, 1_000, { modelCalls: 1 }),
        // Subsequent normal turn so SQLite is queried and the merged window participates as a candidate.
        userLine(T0 + 5_000, 'Normal turn', 2),
        answerLine(T0 + 5_500, 'Ok'),
        richTurnLine(T0 + 6_000, 1_000, { modelCalls: 1 }),
      ],
    });
    await writeTraces([
      traceRow('unfinished-p0', sid, T0 + 300, { prefillMs: 45, prefillTokens: 450, clientTurn: 1 }),
      traceRow('normal-p2', sid, T0 + 5_400, { prefillMs: 70, prefillTokens: 700, clientTurn: 3 }),
    ]);

    const { status, body } = await getDetail(sid);
    expect(status).toBe(200);
    expect(body.turns).toMatchObject([
      { prefillMs: null, prefillTokens: null, prefillCalls: null },
      { prefillMs: 70, prefillTokens: 700, prefillCalls: 1 },
    ]);
  });

  it('disambiguates an indexed wake turn and an indexed typed turn sharing a floored second', async () => {
    const sid = id(0x79);
    const dir = writeSession(home, { id: sid, cwd: '/Users/dev/proj', lines: null });
    const legacy = (sessionId: string, secs: number, xai: boolean, update: Record<string, unknown>) =>
      JSON.stringify({
        timestamp: secs,
        method: xai ? '_x.ai/session/update' : 'session/update',
        params: { sessionId, update },
      });
    const S = 1_700_000_010;
    const MS = S * 1000;
    writeFileSync(
      join(dir, 'updates.jsonl'),
      `${[
        // Typed Turn 1 (promptIndex 0) in floored second S.
        legacy(sid, S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Typed turn' },
          _meta: { promptIndex: 0 },
        }),
        legacy(sid, S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'typed-0',
          stop_reason: 'end_turn',
          elapsed_ms: 350,
          usage: { inputTokens: 500, outputTokens: 50, modelCalls: 1 },
        }),
        // Wake Turn 2 (promptIndex 1) in the same floored second S.
        legacy(sid, S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Task finished wake' },
          _meta: { hideFromScrollback: true, promptIndex: 1 },
        }),
        legacy(sid, S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'task-completed-t1',
          stop_reason: 'end_turn',
          elapsed_ms: 350,
          usage: { inputTokens: 600, outputTokens: 60, modelCalls: 1 },
        }),
        // Trailing open wake (promptIndex 2) also in floored second S.
        legacy(sid, S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Second wake still open' },
          _meta: { hideFromScrollback: true, promptIndex: 2 },
        }),
      ].join('\n')}\n`,
    );

    // Also verify a rewound indexed wake preserves its clientTurn rather than wiping out a surviving turn.
    const rwSid = id(0x7a);
    const rwDir = writeSession(home, { id: rwSid, cwd: '/Users/dev/proj', lines: null });
    writeFileSync(
      join(rwDir, 'updates.jsonl'),
      `${[
        legacy(rwSid, S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Kept typed turn' },
          _meta: { promptIndex: 0 },
        }),
        legacy(rwSid, S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'kept-0',
          stop_reason: 'end_turn',
          elapsed_ms: 300,
          usage: { inputTokens: 400, outputTokens: 40, modelCalls: 1 },
        }),
        legacy(rwSid, S, false, {
          sessionUpdate: 'user_message_chunk',
          content: { type: 'text', text: 'Rewound wake' },
          _meta: { hideFromScrollback: true, promptIndex: 1 },
        }),
        legacy(rwSid, S, true, {
          sessionUpdate: 'turn_completed',
          prompt_id: 'task-completed-rw',
          stop_reason: 'end_turn',
          elapsed_ms: 300,
          usage: { inputTokens: 450, outputTokens: 45, modelCalls: 1 },
        }),
        legacy(rwSid, S, true, { sessionUpdate: 'rewind_marker', target_prompt_index: 1 }),
      ].join('\n')}\n`,
    );

    await writeTraces([
      traceRow('wake-t1', sid, MS + 300, { durationMs: 200, prefillMs: 60, prefillTokens: 600, clientTurn: 1 }),
      traceRow('wake-t2', sid, MS + 700, { durationMs: 200, prefillMs: 90, prefillTokens: 900, clientTurn: 2 }),
      traceRow('wake-open', sid, MS + 950, { durationMs: 100, prefillMs: 120, prefillTokens: 1_200, clientTurn: 3 }),
      traceRow('rw-wake-kept', rwSid, MS + 300, { durationMs: 200, prefillMs: 55, prefillTokens: 550, clientTurn: 1 }),
      traceRow('rw-wake-drop', rwSid, MS + 700, { durationMs: 200, prefillMs: 85, prefillTokens: 850, clientTurn: 2 }),
    ]);

    const res = await getDetail(sid);
    expect(res.status).toBe(200);
    expect(res.body.turns).toMatchObject([
      { prefillMs: 60, prefillTokens: 600, prefillCalls: 1 },
      { prefillMs: 90, prefillTokens: 900, prefillCalls: 1 },
    ]);

    const rwRes = await getDetail(rwSid);
    expect(rwRes.status).toBe(200);
    expect(rwRes.body.turns).toMatchObject([{ prefillMs: 55, prefillTokens: 550, prefillCalls: 1 }]);
  });

  it('scales linearly across 5,000 turns and 20,000 trace rows', () => {
    const sid = id(0x7b);
    const turnCount = 5_000;
    const callsPerTurn = 4;
    const reader = new AgentSessionsReader({ agentHome: home });
    const template = reader.detail(P)!;

    const transcript: typeof template.transcript = [];
    const turns: typeof template.turns = [];
    for (let k = 0; k < turnCount; k += 1) {
      const start = T0 + k * 10_000;
      const end = start + 5_000;
      transcript.push(
        { kind: 'user', ts: start, text: `p${String(k)}`, promptIndex: k },
        { kind: 'turn-end', ts: end, stopReason: 'end_turn', elapsedMs: 5_000 },
      );
      turns.push({
        promptId: `scale-${String(k)}`,
        ts: end,
        inputTokens: 1_000,
        outputTokens: 100,
        cachedTokens: 0,
        reasoningTokens: 0,
        elapsedMs: 5_000,
        ttftMs: 100,
        prefillMs: null,
        prefillTokens: null,
        prefillCalls: null,
        modelCalls: callsPerTurn,
        decodeTps: 50,
        model: 'qwen3_5',
      });
    }
    const detail = {
      ...template,
      session: { ...template.session, id: sid },
      transcript,
      turns,
    };

    const dash = openDashboardDb(':memory:');
    try {
      const insert = dash.sqlite.prepare(
        `INSERT INTO traces (trace_id, client_session, client_call, client_turn, ts, model_key, outcome, duration_ms, prefill_ms, prefill_tokens)
         VALUES (?, ?, 'turn', ?, ?, 'qwen3_5', 'ok', 200, ?, ?)`,
      );
      dash.sqlite.exec('BEGIN');
      for (let k = 0; k < turnCount; k += 1) {
        const start = T0 + k * 10_000;
        for (let j = 0; j < callsPerTurn; j += 1) {
          insert.run(`sc-${String(k)}-${String(j)}`, sid, k + 1, start + (j + 1) * 1_000, 10 + j, (j + 1) * 100);
        }
      }
      dash.sqlite.exec('COMMIT');

      const started = performance.now();
      const enriched = withTracePrefill(dash.sqlite, detail);
      const elapsedMs = performance.now() - started;

      expect(elapsedMs).toBeLessThan(500);
      expect(enriched.turns).toHaveLength(turnCount);
      for (let k = 0; k < turnCount; k += 1) {
        const turn = enriched.turns[k]!;
        expect(turn.prefillMs).toBe(46);
        expect(turn.prefillTokens).toBe(1_000);
        expect(turn.prefillCalls).toBe(callsPerTurn);
      }
      expect(detail.turns[0]!.prefillMs).toBeNull();
    } finally {
      dash.close();
    }
  });
});

describe('GET /api/sessions/:id/timeline', () => {
  type Timeline = {
    turn: number;
    turns: number;
    range: { startMs: number; leadMs: number } | null;
    lanes: { id: string; noSteps: string | null }[];
    spans: { lane: string; kind: string }[];
    handoffs: { lane: string; kind: string; atMs: number }[];
    transcriptError?: string;
    error?: string;
  };
  const timeline = (sid: string, query: string) =>
    json<Timeline>(`/api/sessions/${encodeURIComponent(sid)}/timeline${query}`);

  it('serves one turn of the fixture as lanes, spans and handoffs', async () => {
    const one = await timeline(P, '?turn=1');
    expect(one.status).toBe(200);
    expect(one.body.lanes.map((l) => [l.id, l.noSteps])).toEqual([
      ['main', null],
      [C1, 'out-of-range'],
      [C2, 'empty'],
    ]);
    expect(one.body.spans.filter((s) => s.lane === 'main')).toHaveLength(10);
    expect(one.body.handoffs.map((h) => [h.lane, h.kind, h.atMs])).toEqual([
      [C1, 'spawn', 48],
      [C1, 'return', 50],
      [C2, 'spawn', 49],
    ]);
    const two = await timeline(P, '?turn=2');
    expect(two.status).toBe(200);
    expect(two.body.range?.leadMs).toBe(1004);
  });

  it('serves metadata only: no prompt, text, tool title, tool input or output, or error text', async () => {
    const parsed = parseUpdates(readFileSync(join(sessionDir(PROJ, P), 'updates.jsonl'), 'utf8'));
    const secrets = new Set<string>();
    for (const e of parsed.transcript) {
      if (e.kind === 'user' || e.kind === 'assistant' || e.kind === 'thinking') secrets.add(e.text);
      if (e.kind === 'tool') for (const text of [e.title, e.input, e.output]) if (text !== undefined) secrets.add(text);
      if (e.kind === 'turn-end' && e.error !== undefined) secrets.add(e.error);
      if (e.kind === 'subagent' && e.error !== undefined) secrets.add(e.error);
    }
    // A tool whose title is its own name: the name is metadata and is served.
    for (const e of parsed.transcript) if (e.kind === 'tool') secrets.delete(e.name);
    secrets.delete('');
    expect(secrets.size).toBeGreaterThan(5);
    const strings: string[] = [];
    const walk = (value: unknown): void => {
      if (typeof value === 'string') strings.push(value);
      else if (Array.isArray(value)) for (const item of value) walk(item);
      else if (typeof value === 'object' && value !== null) for (const item of Object.values(value)) walk(item);
    };
    for (const turn of [1, 2]) {
      const { body } = await timeline(P, `?turn=${String(turn)}`);
      walk(body);
    }
    expect(strings.length).toBeGreaterThan(0);
    for (const value of strings) expect(secrets.has(value), value).toBe(false);
  });

  it('a woken turn: the detail body holds the wake entry, the timeline body never its text', async () => {
    writeSession(home, { id: WOKEN_PARENT, lines: wokenParentLines() });
    for (const child of WOKEN_CHILDREN) {
      writeSession(home, {
        id: child.id,
        lines: wokenChildLines(child),
        parent: { id: WOKEN_PARENT, status: 'completed', description: child.description },
      });
    }
    const detail = await json<{ transcript: Array<{ kind: string; cause?: string; text?: string }> }>(
      `/api/sessions/${WOKEN_PARENT}`,
    );
    expect(detail.body.transcript.filter((e) => e.kind === 'wake')).toEqual([
      expect.objectContaining({
        cause: 'workflow',
        workflow: expect.objectContaining({
          name: 'deep-research',
          snapshot: expect.objectContaining({ status: 'complete' }),
        }),
        text: HIDDEN_TEXT,
      }),
    ]);
    const detailText = JSON.stringify(detail.body);
    for (const prose of WOKEN_PROSE) expect(detailText).toContain(prose);
    const { status, body } = await timeline(WOKEN_PARENT, '?turn=2');
    expect(status).toBe(200);
    expect(body.lanes).toHaveLength(8);
    expect(body.spans.filter((s) => s.lane === 'main')[0]?.kind).toBe('idle');
    const strings: string[] = [];
    const walk = (value: unknown): void => {
      if (typeof value === 'string') strings.push(value);
      else if (Array.isArray(value)) for (const item of value) walk(item);
      else if (typeof value === 'object' && value !== null) for (const item of Object.values(value)) walk(item);
    };
    walk(body);
    expect(strings.length).toBeGreaterThan(0);
    const serialized = JSON.stringify(body);
    for (const prose of WOKEN_PROSE) expect(serialized).not.toContain(prose);
    for (const value of strings) {
      expect(value).not.toBe('workflow');
      expect(value).not.toBe('deep-research');
    }
  });

  it('400s a bad turn before anything else, then 404s an unknown session or turn', async () => {
    for (const query of ['', '?turn=', '?turn=0', '?turn=-1', '?turn=abc', '?turn=1.5']) {
      const res = await timeline(id(0x99), query);
      expect(res.status, query).toBe(400);
      expect(res.body.error).toBe('turn must be a positive integer');
    }
    const unknown = await timeline(id(0x99), '?turn=1');
    expect(unknown.status).toBe(404);
    expect(unknown.body.error).toBe(`Session ${id(0x99)} not found`);
    expect((await timeline(D, '?turn=1')).status).toBe(404);
    const past = await timeline(P, '?turn=99');
    expect(past.status).toBe(404);
    expect(past.body.error).toBe(`Turn 99 not found in session ${P}`);
  });

  it('404s the trailing entries after the last turn when they hold no work', async () => {
    const sid = '01c20000-0000-7000-8000-000000000001';
    const T0 = 1_800_000_000_000;
    writeSession(home, {
      id: sid,
      lines: [userLine(T0, 'Go'), answerLine(T0 + 10, 'Done'), turnLine(T0 + 20, 20), modelLine(T0 + 30, 'other')],
    });
    expect((await timeline(sid, '?turn=1')).status).toBe(200);
    const trailing = await timeline(sid, '?turn=2');
    expect(trailing.status).toBe(404);
    expect(trailing.body.error).toBe(`Turn 2 not found in session ${sid}`);
  });

  it('answers 200 with the transcript error for any turn when the transcript cannot be read', async () => {
    const updates = join(sessionDir(PROJ, P), 'updates.jsonl');
    rmSync(updates);
    mkdirSync(updates);
    for (const turn of [1, 99]) {
      const { status, body } = await timeline(P, `?turn=${String(turn)}`);
      expect(status).toBe(200);
      expect(body).toMatchObject({ turn, turns: 0, range: null, lanes: [], spans: [], handoffs: [] });
      expect(body.transcriptError).toBe('updates.jsonl is not a regular file');
    }
  });

  it('is answered by the worker, also over the RPC port', async () => {
    expect(routeThreadFor('GET', `/api/sessions/${P}/timeline`)).toBe('worker');
    const { port1, port2 } = new MessageChannel();
    const dispose = serveRuntimeOverPort(runtime, bindEventTargetPort(port2));
    const client = createRpcClient(bindEventTargetPort(port1));
    try {
      const res = await createTestClient(client).fetch(`/api/sessions/${P}/timeline?turn=1`);
      expect(res.status).toBe(200);
      expect(((await res.json()) as Timeline).lanes).toHaveLength(3);
    } finally {
      client.close();
      dispose();
    }
  });
});

describe('GET /api/sessions/:id/pictures/:call/:n', () => {
  const PIC = id(0x30);
  const T0 = 1_800_000_000_000;
  const ODD = 'toolu_"odd/../call';
  const b64 = (text: string) => Buffer.from(text).toString('base64');
  const image = (data: string, mimeType: string) => ({ type: 'content', content: { type: 'image', data, mimeType } });
  const read = (at: number, call: string, blocks: unknown[]) => ({
    at,
    update: { sessionUpdate: 'tool_call_update', toolCallId: call, status: 'completed', content: blocks },
  });
  const picture = (sid: string, call: string, n: string | number) =>
    json<{ mediaType?: string; data?: string; error?: string }>(
      `/api/sessions/${encodeURIComponent(sid)}/pictures/${encodeURIComponent(call)}/${n}`,
    );
  const write = (agentHome: string, lines: ReturnType<typeof read | typeof userLine>[]) =>
    writeSession(agentHome, { id: PIC, cwd: '/Users/dev/proj', lines });

  it('serves the n-th image block of the call; 404 for an unknown session, call or index; 400 for a bad index', async () => {
    write(home, [
      userLine(T0, 'look', 0),
      read(T0 + 1, 'call_png', [image(b64('png-1'), 'image/png')]),
      read(T0 + 2, ODD, [image(b64('page-4'), 'image/jpeg'), image(b64('page-5'), 'image/JPEG')]),
    ]);
    expect(await picture(PIC, 'call_png', 0)).toEqual({
      status: 200,
      body: { mediaType: 'image/png', data: b64('png-1') },
    });
    expect((await picture(PIC, ODD, 1)).body).toEqual({ mediaType: 'image/jpeg', data: b64('page-5') });
    expect((await picture(PIC, ODD, 2)).status).toBe(404);
    expect((await picture(PIC, 'call_none', 0)).status).toBe(404);
    expect((await picture(GONE, 'call_png', 0)).status).toBe(404);
    for (const bad of ['x', '-1', '1.5', '1234567']) expect((await picture(PIC, 'call_png', bad)).status).toBe(400);
  });

  it('415 for a picture type other than png, jpeg, webp or gif; 413 past 4 MiB', async () => {
    write(home, [
      userLine(T0, 'look', 0),
      read(T0 + 1, 'call_svg', [image(b64('<svg onload="x()"/>'), 'image/svg+xml')]),
      read(T0 + 2, 'call_big', [image('A'.repeat((4 * 1024 * 1024 * 4) / 3 + 8), 'image/png')]),
      read(T0 + 3, 'call_gif', [image(b64('GIF89a'), 'image/gif'), image(b64('RIFF'), 'image/webp')]),
    ]);
    expect((await picture(PIC, 'call_svg', 0)).status).toBe(415);
    expect((await picture(PIC, 'call_big', 0)).status).toBe(413);
    expect((await picture(PIC, 'call_gif', 0)).status).toBe(200);
    expect((await picture(PIC, 'call_gif', 1)).body.mediaType).toBe('image/webp');
  });

  it('404 for a call a rewind removed', async () => {
    write(home, [
      userLine(T0, 'look', 0),
      read(T0 + 1, 'call_png', [image(b64('png-1'), 'image/png')]),
      { at: T0 + 2, xai: true, update: { sessionUpdate: 'rewind_marker', target_prompt_index: 0 } },
    ]);
    expect((await picture(PIC, 'call_png', 0)).status).toBe(404);
  });

  it('serves a session of the Chat agent home, on the worker, also over the RPC port', async () => {
    write(join(base, 'chat', 'chat-agent'), [
      userLine(T0, 'look', 0),
      read(T0 + 1, 'call_png', [image(b64('chat-png'), 'image/png')]),
    ]);
    expect((await picture(PIC, 'call_png', 0)).body).toEqual({ mediaType: 'image/png', data: b64('chat-png') });
    expect(routeThreadFor('GET', `/api/sessions/${PIC}/pictures/call_png/0`)).toBe('worker');
    const { port1, port2 } = new MessageChannel();
    const dispose = serveRuntimeOverPort(runtime, bindEventTargetPort(port2));
    const client = createRpcClient(bindEventTargetPort(port1));
    try {
      const res = await createTestClient(client).fetch(`/api/sessions/${PIC}/pictures/call_png/0`);
      expect(res.status).toBe(200);
      expect(((await res.json()) as { data: string }).data).toBe(b64('chat-png'));
    } finally {
      client.close();
      dispose();
    }
  });

  it('serves sidecar use_tool BROWSER_SHOT screenshots for agent and Chat sessions, 404s when rewound, and 413s past 4 MiB', async () => {
    const HEADER = formatShotText({ url: 'https://shop.example/cart', title: 'Cart', width: 1280, height: 800 });
    const JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x11, 0x22, 0x33]);
    const DIRECT = Buffer.from([0xff, 0xd8, 0xff, 0xe1, 0xaa, 0xbb, 0xcc, 0xdd]);
    const shotsDir = join(base, 'chat', 'browser-shots');
    const shotUpdate = (at: number, call: string, text: string) => ({
      at,
      update: {
        sessionUpdate: 'tool_call_update',
        toolCallId: call,
        status: 'completed',
        rawOutput: {
          type: 'MCP',
          server_name: 'mlx_browser',
          tool_name: 'browser_screenshot',
          output: { OkayOutput: text },
        },
      },
    });
    const CHAT_PIC = id(0x31);
    writeSession(home, {
      id: PIC,
      cwd: '/Users/dev/proj',
      lines: [
        userLine(T0, 'take shots', 0),
        shotUpdate(T0 + 1, ODD, `${HEADER}\n[image content will be provided separately]`),
        shotUpdate(T0 + 2, 'call_direct', `${HEADER}\ndata:image/jpeg;base64,${DIRECT.toString('base64')}`),
        shotUpdate(T0 + 3, 'call_big', `${HEADER}\n[image content will be provided separately]`),
        userLine(T0 + 4, 'cut me', 1),
        shotUpdate(T0 + 5, 'call_rewound', `${HEADER}\n[image content will be provided separately]`),
        { at: T0 + 6, xai: true, update: { sessionUpdate: 'rewind_marker', target_prompt_index: 1 } },
      ],
    });
    writeSession(join(base, 'chat', 'chat-agent'), {
      id: CHAT_PIC,
      cwd: join(base, 'chat', 'chat-workspace'),
      lines: [
        userLine(T0, 'chat shot', 0),
        shotUpdate(T0 + 1, 'call_chat_shot', `${HEADER}\n[image content will be provided separately]`),
      ],
    });
    expect(writeBrowserShot(shotsDir, PIC, ODD, { mimeType: 'image/jpeg', data: JPEG.toString('base64') })).toBe(
      JPEG.length,
    );
    expect(
      writeBrowserShot(shotsDir, PIC, 'call_direct', { mimeType: 'image/jpeg', data: JPEG.toString('base64') }),
    ).toBe(JPEG.length);
    expect(
      writeBrowserShot(shotsDir, PIC, 'call_rewound', { mimeType: 'image/jpeg', data: JPEG.toString('base64') }),
    ).toBe(JPEG.length);
    writeFileSync(
      join(shotsDir, PIC, `${browserShotHash('call_big')}.jpg`),
      Buffer.alloc(MAX_BROWSER_SHOT_BYTES + 1, 0xff),
    );
    expect(
      writeBrowserShot(shotsDir, CHAT_PIC, 'call_chat_shot', { mimeType: 'image/jpeg', data: JPEG.toString('base64') }),
    ).toBe(JPEG.length);

    const detail = await json<{ transcript: Array<{ kind: string; id?: string; pictures?: unknown[] }> }>(
      `/api/sessions/${PIC}`,
    );
    expect(detail.status).toBe(200);
    expect(detail.body.transcript.find((e) => e.kind === 'tool' && e.id === ODD)?.pictures).toEqual([
      { n: 0, mediaType: 'image/jpeg', bytes: JPEG.length, width: 1280, height: 800 },
    ]);
    expect(await picture(PIC, ODD, 0)).toEqual({
      status: 200,
      body: { mediaType: 'image/jpeg', data: JPEG.toString('base64') },
    });
    expect((await picture(PIC, ODD, 1)).status).toBe(404);
    expect((await picture(PIC, 'call_rewound', 0)).status).toBe(404);
    expect((await picture(PIC, 'call_big', 0)).status).toBe(413);
    expect((await picture(PIC, 'call_direct', 0)).body).toEqual({
      mediaType: 'image/jpeg',
      data: DIRECT.toString('base64'),
    });

    const chatDetail = await json<{ transcript: Array<{ kind: string; id?: string; pictures?: unknown[] }> }>(
      `/api/sessions/${CHAT_PIC}`,
    );
    expect(chatDetail.status).toBe(200);
    expect(chatDetail.body.transcript.find((e) => e.kind === 'tool' && e.id === 'call_chat_shot')?.pictures).toEqual([
      { n: 0, mediaType: 'image/jpeg', bytes: JPEG.length, width: 1280, height: 800 },
    ]);
    expect(await picture(CHAT_PIC, 'call_chat_shot', 0)).toEqual({
      status: 200,
      body: { mediaType: 'image/jpeg', data: JPEG.toString('base64') },
    });
  });
});

describe('PATCH /api/sessions/:id', () => {
  it('sets the title like grok /rename and keeps every other field', async () => {
    const dir = sessionDir(PROJ, P);
    const before = readSummary(dir);
    const res = await rename(P, '  New\u0007 name‮  ');
    expect(res).toEqual({ status: 200, body: { id: P, title: 'New name' } });

    const after = readSummary(dir);
    expect(after.generated_title).toBe('New name');
    expect(after.title_is_manual).toBe(true);
    // Not empty before, so grok leaves it.
    expect(after.session_summary).toBe('Research the project');
    expect(after.updated_at).not.toBe(before.updated_at);
    expect(Date.parse(after.updated_at as string)).toBeGreaterThan(Date.now() - 60_000);
    const strip = (s: Record<string, unknown>) => {
      const { generated_title: _g, title_is_manual: _t, updated_at: _u, ...rest } = s;
      return rest;
    };
    expect(strip(after)).toEqual(strip(before));
    // serde `to_vec_pretty` layout, and no temp file left behind.
    expect(readFileSync(join(dir, 'summary.json'), 'utf8')).toBe(JSON.stringify(after, null, 2));
    expect(readFileSync(join(dir, 'title_refresh_idx'), 'utf8')).toBe('2');
    expect(readdirSync(dir).filter((n) => n.endsWith('.tmp'))).toEqual([]);

    const list = await json<{ sessions: { id: string; title: string; live: boolean }[] }>('/api/sessions');
    // Our own write does not make the session look busy.
    expect(list.body.sessions.find((s) => s.id === P)).toMatchObject({ title: 'New name', live: false });
  });

  it('mirrors the title into an empty session_summary', async () => {
    expect((await rename(F, 'Forked work')).status).toBe(200);
    expect(readSummary(sessionDir(PROJ, F))).toMatchObject({
      generated_title: 'Forked work',
      session_summary: 'Forked work',
      title_is_manual: true,
    });
  });

  it('allows a second rename and a delete right after our own rename', async () => {
    expect((await rename(P, 'First')).status).toBe(200);
    expect((await rename(P, 'Second')).status).toBe(200);
    expect(readSummary(sessionDir(PROJ, P)).generated_title).toBe('Second');
    expect((await api.fetch(`/api/sessions/${P}`, { method: 'DELETE' })).status).toBe(200);
  });

  it('409s while the session or an ancestor is open in a live TUI', async () => {
    register(P);
    const original = readFileSync(join(sessionDir(PROJ, P), 'summary.json'), 'utf8');
    const res = await rename(P, 'Nope');
    expect(res.status).toBe(409);
    expect(res.body.error).toContain('open in a running mlx agent');
    expect(readFileSync(join(sessionDir(PROJ, P), 'summary.json'), 'utf8')).toBe(original);
    const child = await rename(C1, 'Nope');
    expect(child.status).toBe(409);
    expect(child.body.error).toContain(`via parent ${P}`);
  });

  it('ignores a registry entry whose pid is dead', async () => {
    register(P, 2 ** 31 - 2);
    expect((await rename(P, 'Fine')).status).toBe(200);
  });

  it('409s when any session file was written in the last 30 s', async () => {
    touchNow(join(sessionDir(PROJ, P), 'updates.jsonl'));
    const res = await rename(P, 'Nope');
    expect(res.status).toBe(409);
    expect(res.body.error).toContain('last 30 s');
    expect(readSummary(sessionDir(PROJ, P)).generated_title).toBe('Research the project layout');
  });

  it('409s when active_sessions.json cannot be parsed', async () => {
    writeFileSync(join(home, 'active_sessions.json'), '{not json');
    expect((await rename(P, 'Nope')).status).toBe(409);
  });

  it('400s a bad body and 404s an unknown id first', async () => {
    const bad: [string, unknown][] = [
      ['missing title', {}],
      ['non-string', { title: 42 }],
      ['blank after stripping controls', { title: ' \u0007‎ ' }],
      ['101 scalars', { title: '😀'.repeat(101) }],
      ['over the byte guard', { title: 'a'.repeat(465) }],
    ];
    for (const [, body] of bad) {
      const res = await api.fetch(`/api/sessions/${P}`, { method: 'PATCH', body: JSON.stringify(body) });
      expect(res.status).toBe(400);
    }
    expect((await api.fetch(`/api/sessions/${P}`, { method: 'PATCH', rawBody: '{oops' })).status).toBe(400);
    expect((await api.fetch(`/api/sessions/${P}`, { method: 'PATCH' })).status).toBe(400);
    expect((await api.fetch(`/api/sessions/${id(0x99)}`, { method: 'PATCH', rawBody: '{oops' })).status).toBe(404);
    expect((await rename('..', 'x')).status).toBe(404);
    expect((await rename('a/b', 'x')).status).toBe(400);
    expect((await rename(P, '😀'.repeat(100))).status).toBe(200);
    expect(readSummary(sessionDir(PROJ, P)).generated_title).toBe('😀'.repeat(100));
  });
});

describe('DELETE /api/sessions/:id', () => {
  it('removes the session and its subagent children, across cwd folders, and nothing else', async () => {
    const res = await json<{ deleted: string[] }>(`/api/sessions/${P}`, { method: 'DELETE' });
    expect(res.status).toBe(200);
    expect(res.body.deleted[0]).toBe(P);
    expect([...res.body.deleted].sort()).toEqual([P, C1, C2, G].sort());
    for (const [folder, sid] of [
      [PROJ, P],
      [PROJ, C1],
      [WORKTREE, C2],
      [PROJ, G],
    ] as const) {
      expect(existsSync(sessionDir(folder, sid))).toBe(false);
    }
    // The fork keeps pointing at a parent that is gone, as grok leaves it.
    expect(existsSync(sessionDir(PROJ, F))).toBe(true);
    expect(existsSync(sessionDir('%2FUsers%2Fdev%2Fother', M))).toBe(true);
    expect(existsSync(join(home, 'sessions', PROJ, 'prompt_history.jsonl'))).toBe(true);
    expect(existsSync(join(home, 'sessions', 'session_search.sqlite'))).toBe(true);
    expect(existsSync(join(home, 'sessions', WORKTREE))).toBe(true);

    expect((await api.fetch(`/api/sessions/${P}`)).status).toBe(404);
    expect((await json<{ sessions: { id: string }[] }>('/api/sessions')).body.sessions.map((s) => s.id)).toEqual([
      M,
      F,
    ]);
    const fork = await json<{ session: { parent: unknown } }>(`/api/sessions/${F}`);
    expect(fork.body.session.parent).toEqual({ id: P, title: null });
    expect((await api.fetch(`/api/sessions/${P}`, { method: 'DELETE' })).status).toBe(404);
  });

  it('deletes sidecar browser screenshots for the session and its subagents without touching other sessions', async () => {
    const shotsDir = join(base, 'chat', 'browser-shots');
    const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x01, 0x02, 0x03]).toString('base64');
    expect(writeBrowserShot(shotsDir, P, 'call_p', { mimeType: 'image/jpeg', data: jpeg })).not.toBeNull();
    expect(writeBrowserShot(shotsDir, C1, 'call_c1', { mimeType: 'image/jpeg', data: jpeg })).not.toBeNull();
    expect(writeBrowserShot(shotsDir, M, 'call_m', { mimeType: 'image/jpeg', data: jpeg })).not.toBeNull();

    const res = await json<{ deleted: string[] }>(`/api/sessions/${P}`, { method: 'DELETE' });
    expect(res.status).toBe(200);
    expect(existsSync(join(shotsDir, P))).toBe(false);
    expect(existsSync(join(shotsDir, C1))).toBe(false);
    expect(existsSync(join(shotsDir, M))).toBe(true);
  });

  it('409s and removes nothing while the session or an ancestor is live', async () => {
    register(P);
    expect((await api.fetch(`/api/sessions/${P}`, { method: 'DELETE' })).status).toBe(409);
    expect((await api.fetch(`/api/sessions/${G}`, { method: 'DELETE' })).status).toBe(409);
    expect(existsSync(sessionDir(PROJ, P))).toBe(true);
    expect(existsSync(sessionDir(PROJ, G))).toBe(true);
  });

  it('409s the whole delete when one child was written in the last 30 s', async () => {
    touchNow(join(sessionDir(PROJ, G), 'summary.json'));
    const res = await json<{ error: string }>(`/api/sessions/${P}`, { method: 'DELETE' });
    expect(res.status).toBe(409);
    expect(res.body.error).toContain(G);
    for (const sid of [P, C1, G]) expect(existsSync(sessionDir(PROJ, sid))).toBe(true);
    expect(existsSync(sessionDir(WORKTREE, C2))).toBe(true);
  });

  it('rejects traversal ids and never follows symlinks out of the sessions folder', async () => {
    const outside = join(base, 'outside');
    mkdirSync(outside);
    writeFileSync(join(outside, 'keep.txt'), 'keep');

    // URL parsing folds `..` and `%2E%2E` away before routing; what reaches the
    // handler as one segment is refused by its shape.
    for (const path of ['/api/sessions/..', '/api/sessions/%2E%2E']) {
      expect((await api.fetch(path, { method: 'DELETE' })).status).toBe(404);
    }
    for (const path of ['/api/sessions/a%2Fb', `/api/sessions/.${P}`, `/api/sessions/${PROJ}%2F${P}`]) {
      expect((await api.fetch(path, { method: 'DELETE' })).status).toBe(400);
    }
    expect(existsSync(sessionDir(PROJ, P))).toBe(true);

    // A symlinked session folder is never indexed, so it cannot be named.
    const linkedId = id(0x40);
    const linkedTarget = join(base, 'linked-session');
    mkdirSync(linkedTarget);
    writeFileSync(
      join(linkedTarget, 'summary.json'),
      readFileSync(join(sessionDir(PROJ, P), 'summary.json'), 'utf8').replace(P, linkedId),
    );
    symlinkSync(linkedTarget, sessionDir(PROJ, linkedId));
    expect((await api.fetch(`/api/sessions/${linkedId}`, { method: 'DELETE' })).status).toBe(404);
    expect(existsSync(join(linkedTarget, 'summary.json'))).toBe(true);

    // A child folder that is a symlink is skipped; a symlink inside a session is
    // unlinked, not followed.
    const c2Real = join(base, 'c2-real');
    cpSync(sessionDir(WORKTREE, C2), c2Real, { recursive: true });
    rmSync(sessionDir(WORKTREE, C2), { recursive: true });
    symlinkSync(c2Real, sessionDir(WORKTREE, C2));
    symlinkSync(outside, join(sessionDir(PROJ, P), 'terminal'));
    setMtimes(home, Date.now() - DAY);

    const res = await json<{ deleted: string[] }>(`/api/sessions/${P}`, { method: 'DELETE' });
    expect(res.status).toBe(200);
    expect([...res.body.deleted].sort()).toEqual([P, C1, G].sort());
    expect(readFileSync(join(outside, 'keep.txt'), 'utf8')).toBe('keep');
    expect(existsSync(join(c2Real, 'summary.json'))).toBe(true);
    expect(lstatSync(sessionDir(WORKTREE, C2)).isSymbolicLink()).toBe(true);
  });
});

describe('Sessions API over the RPC port', () => {
  it('lists, renames and refuses over a real MessageChannel', async () => {
    // Keep a real Worker thread here so MessageChannel + Worker IPC stay exercised end-to-end.
    const threadedRuntime = createDashboardRuntime({
      dbPath: ':memory:',
      tracesDir: join(base, 'traces'),
      modelsDir: join(base, 'models'),
      agentHome: home,
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        readEndpoint: async () => null,
        secrets: new MemorySecretStore(),
      },
    });
    const { port1, port2 } = new MessageChannel();
    const dispose = serveRuntimeOverPort(threadedRuntime, bindEventTargetPort(port2));
    const client = createRpcClient(bindEventTargetPort(port1));
    const rpc = createTestClient(client);
    try {
      const list = await rpc.fetch('/api/sessions?limit=2');
      expect(list.status).toBe(200);
      expect(((await list.json()) as { sessions: { id: string }[] }).sessions.map((s) => s.id)).toEqual([M, P]);
      const renamed = await rpc.fetch(`/api/sessions/${M}`, {
        method: 'PATCH',
        body: JSON.stringify({ title: 'Via port' }),
      });
      expect(renamed.status).toBe(200);
      expect(await renamed.json()).toEqual({ id: M, title: 'Via port' });
      register(P);
      const refused = await rpc.fetch(`/api/sessions/${P}`, { method: 'DELETE' });
      expect(refused.status).toBe(409);
      expect(((await refused.json()) as { error: string }).error).toContain('running mlx agent');
    } finally {
      client.close();
      dispose();
      await threadedRuntime.close();
    }
  });
});

describe('write guards', () => {
  it('containedSessionDir refuses a session reached through a symlinked cwd folder', () => {
    const sessionsRoot = join(home, 'sessions');
    symlinkSync(join(sessionsRoot, PROJ), join(sessionsRoot, '%2Flinked'));
    expect(() => containedSessionDir(sessionsRoot, { id: P, dir: join(sessionsRoot, '%2Flinked', P) })).toThrow(
      SessionWriteError,
    );
    expect(() => containedSessionDir(sessionsRoot, { id: P, dir: `${sessionsRoot}/${PROJ}/../${PROJ}/${P}` })).toThrow(
      'direct <cwd>/<id>',
    );
    expect(() => containedSessionDir(join(sessionsRoot, PROJ), { id: P, dir: sessionDir(PROJ, P) })).toThrow(
      SessionWriteError,
    );
    expect(containedSessionDir(sessionsRoot, { id: P, dir: sessionDir(PROJ, P) })).toBe(sessionDir(PROJ, P));
  });

  it('validateRenameTitle strips like grok and trims Rust whitespace only', () => {
    expect(validateRenameTitle(' A\u0085 b‏　')).toBe('A b');
    // U+FEFF is not Rust whitespace, so it stays.
    expect(validateRenameTitle('﻿x')).toBe('﻿x');
    expect(() => validateRenameTitle('\uD800x')).toThrow('Unicode');
  });
});
