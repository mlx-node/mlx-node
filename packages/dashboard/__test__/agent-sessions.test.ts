import {
  appendFileSync,
  chmodSync,
  cpSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  symlinkSync,
  truncateSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { isPidAlive, newestFileMtimeMs, readActiveRegistry } from '../src/agent-sessions/liveness.js';
import {
  AgentSessionsReader,
  type AgentSessionsReaderOptions,
  MAX_UPDATES_BYTES,
  resumeCommand,
} from '../src/agent-sessions/reader.js';
import { DELEGATE_AGENT_NAME, DELEGATE_PROMPT_PREFIX } from '../src/agent-sessions/summary.js';
import { splitCompleteLines } from '../src/agent-sessions/transcript.js';
import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { deleteSession, renameSession, sweepTombstones, TOMBSTONE_PREFIX } from '../src/agent-sessions/writes.js';
import { runAgents } from '../ui/src/lib/agents.js';
import {
  answerLine,
  type EventLine,
  eventsText,
  finishedLine,
  spawnedLine,
  turnLine,
  userLine,
  writeSession,
} from './helpers/agent-session-files.js';

const FIXTURE_HOME = fileURLToPath(new URL('./fixtures/grok-sessions/home', import.meta.url));
const NOW = Date.parse('2026-10-29T12:00:00Z');
const DAY = 24 * 60 * 60 * 1000;
const LIVE_PID = 424242;

const id = (n: number) => `01a20000-0000-7000-8000-${n.toString(16).padStart(12, '0')}`;
const P = id(0x0a);
const C1 = id(0x0b);
const C2 = id(0x0c);
const G = id(0x0d);
const H = id(0x0e);
const K = id(0x0f);
const F = id(0x10);
const M = id(0x11);
const D = id(0x12);
const B = id(0x13);
const X = id(0x14);
const O = id(0x16);
const R = id(0x17);
const GONE = id(0x19);
const PROJ = '%2FUsers%2Fdev%2Fproj';

let home: string;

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

function reader(extra: Partial<AgentSessionsReaderOptions> = {}): AgentSessionsReader {
  return new AgentSessionsReader({
    agentHome: home,
    defaultAgentHome: home,
    now: () => NOW,
    isPidAlive: (pid) => pid === LIVE_PID,
    ...extra,
  });
}

function register(entries: { session_id: string; pid: number }[]): void {
  writeFileSync(
    join(home, 'active_sessions.json'),
    JSON.stringify(
      entries.map((e) => ({ ...e, cwd: '/Users/dev/proj', opened_at: '2026-10-29T03:30:16.660505Z' })),
      null,
      2,
    ),
  );
}

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), 'grok-sessions-'));
  cpSync(FIXTURE_HOME, home, { recursive: true });
  setMtimes(home, NOW - DAY);
});

afterEach(() => {
  rmSync(home, { recursive: true, force: true });
});

describe('AgentSessionsReader.list', () => {
  it('lists only top-level sessions, newest first with microsecond tiebreak', () => {
    const result = reader().list();
    expect(result.sessions.map((s) => s.id)).toEqual([M, P, F]);
    expect(result.total).toBe(3);
    expect(result.cwds).toEqual(['/Users/dev/other', '/Users/dev/proj']);
  });

  it('excludes hidden subagents, headless runs, husks, ambiguous ids, bad and mismatched summaries', () => {
    const r = reader();
    const listed = new Set(r.list({ limit: 500 }).sessions.map((s) => s.id));
    for (const hidden of [C1, C2, G, H, K, D, B, X, O, R]) expect(listed.has(hidden)).toBe(false);
    const index = r.scan();
    expect([...index.ambiguous]).toEqual([D]);
    expect(index.sessions.has(D)).toBe(false);
    expect(index.sessions.has(B)).toBe(false);
    expect(index.sessions.has(X)).toBe(false);
    expect(index.sessions.has(id(0x15))).toBe(false);
    expect(index.sessions.has(id(0x18))).toBe(false);
    // Hidden and headless sessions are still indexed for detail views.
    for (const present of [C1, C2, G, H, K, O, R]) expect(index.sessions.has(present)).toBe(true);
  });

  it('builds rows from summary fields and transcript token totals', () => {
    const rows = reader().list().sessions;
    const p = rows.find((s) => s.id === P)!;
    expect(p).toEqual({
      id: P,
      origin: 'agent',
      title: 'Research the project layout',
      cwd: '/Users/dev/proj',
      model: 'Qwen3.8-27B-UD-Q4_K_M',
      branch: 'main',
      createdAt: '2026-10-10T14:41:17.006303Z',
      lastActiveAt: '2026-10-20T10:00:00.000001Z',
      messageCount: 12,
      live: false,
      kind: null,
      parentId: null,
      subagentCount: 3,
      tokens: { input: 38723, output: 104, cached: 28182 },
    });
    const m = rows.find((s) => s.id === M)!;
    expect(m.title).toBe('Renamed session');
    expect(m.tokens).toBeNull();
    const f = rows.find((s) => s.id === F)!;
    // A fork with no messages and no title is not a husk; it points at its source.
    expect(f).toMatchObject({ kind: 'fork', parentId: P, title: '', lastActiveAt: '2026-10-19T00:00:00Z' });
  });

  it('a fork the agent copied (`session/fork`): listed with kind fork, its source as parentId and the kept title', () => {
    const copy = id(0x30);
    const dir = sessionDir(PROJ, copy);
    mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dir, 'summary.json'),
      JSON.stringify({
        info: { id: copy, cwd: '/Users/dev/proj' },
        session_summary: 'Research the project layout',
        generated_title: 'Research the project layout',
        created_at: '2026-10-21T10:00:00Z',
        updated_at: '2026-10-21T10:00:00Z',
        num_messages: 4,
        current_model_id: 'Qwen3.8-27B-UD-Q4_K_M',
        session_kind: 'fork',
        parent_session_id: P,
        forked_at: '2026-10-21T10:00:00Z',
      }),
    );
    writeFileSync(join(dir, 'updates.jsonl'), readFileSync(join(sessionDir(PROJ, P), 'updates.jsonl')));
    setMtimes(dir, NOW - DAY);
    const r = reader();
    const row = r.list({ limit: 500 }).sessions.find((s) => s.id === copy)!;
    expect(row).toMatchObject({ kind: 'fork', parentId: P, title: 'Research the project layout' });
    expect(r.detail(copy)!.session.parent).toEqual({ id: P, title: 'Research the project layout' });
  });

  it('filters by q over title and cwd, by exact cwd, and paginates', () => {
    const r = reader();
    expect(r.list({ q: 'RENAMED' }).sessions.map((s) => s.id)).toEqual([M]);
    expect(r.list({ q: 'dev/other' }).sessions.map((s) => s.id)).toEqual([M]);
    expect(r.list({ cwd: '/Users/dev/proj' }).sessions.map((s) => s.id)).toEqual([P, F]);
    expect(r.list({ cwd: '/Users/dev' }).total).toBe(0);
    const page = r.list({ limit: 1, offset: 1 });
    expect(page.sessions.map((s) => s.id)).toEqual([P]);
    expect(page.total).toBe(3);
    expect(r.list({ limit: 0 }).sessions).toHaveLength(1);
    expect(r.list({ limit: 10_000 }).sessions).toHaveLength(3);
  });

  it('skips symlinked cwd folders, symlinked session dirs, symlinked summaries and dot dirs', () => {
    const sessions = join(home, 'sessions');
    symlinkSync(join(sessions, PROJ), join(sessions, '%2Flinked'));
    symlinkSync(sessionDir(PROJ, P), join(sessions, '%2Ftmp%2Fscratch', id(0x30)));
    const viaLinkedSummary = sessionDir('%2Ftmp%2Fscratch', id(0x31));
    mkdirSync(viaLinkedSummary);
    symlinkSync(join(sessionDir(PROJ, P), 'summary.json'), join(viaLinkedSummary, 'summary.json'));
    const dot = join(sessions, PROJ, `.${id(0x32)}`);
    mkdirSync(dot);
    writeFileSync(
      join(dot, 'summary.json'),
      readFileSync(join(sessionDir(PROJ, P), 'summary.json'), 'utf8').replace(P, `.${id(0x32)}`),
    );

    const r = reader();
    const index = r.scan();
    // Following the cwd link would have made every proj session ambiguous.
    expect([...index.ambiguous]).toEqual([D]);
    for (const skipped of [id(0x30), id(0x31), `.${id(0x32)}`]) expect(index.sessions.has(skipped)).toBe(false);
    expect(r.list().sessions.map((s) => s.id)).toEqual([M, P, F]);
  });

  it('reuses parsed files while (mtime, size) is unchanged and re-reads when either moves', () => {
    const r = reader();
    expect(r.list().sessions.find((s) => s.id === P)!.title).toBe('Research the project layout');
    const summaryPath = join(sessionDir(PROJ, P), 'summary.json');
    const original = readFileSync(summaryPath, 'utf8');
    // Same size, same mtime: the cached parse must be served.
    writeFileSync(summaryPath, original.replace('Research the project layout', 'Research the project LAYOUT'));
    utimesSync(summaryPath, new Date(NOW - DAY), new Date(NOW - DAY));
    expect(r.list().sessions.find((s) => s.id === P)!.title).toBe('Research the project layout');
    utimesSync(summaryPath, new Date(NOW - DAY + 1000), new Date(NOW - DAY + 1000));
    expect(r.list().sessions.find((s) => s.id === P)!.title).toBe('Research the project LAYOUT');

    const updates = join(sessionDir(PROJ, P), 'updates.jsonl');
    appendFileSync(
      updates,
      `${JSON.stringify({
        timestamp: 1791644100,
        method: '_x.ai/session/update',
        params: {
          sessionId: P,
          update: {
            sessionUpdate: 'turn_completed',
            prompt_id: 'p3',
            stop_reason: 'end_turn',
            usage: { inputTokens: 7, outputTokens: 3, cachedReadTokens: 1 },
          },
          _meta: { eventId: `${P}-99`, agentTimestampMs: 1791644100000 },
        },
      })}\n`,
    );
    setMtimes(sessionDir(PROJ, P), NOW - DAY);
    expect(r.list().sessions.find((s) => s.id === P)!.tokens).toEqual({ input: 38730, output: 107, cached: 28183 });
  });

  it('returns an empty list when the sessions root does not exist', () => {
    rmSync(join(home, 'sessions'), { recursive: true });
    expect(reader().list()).toEqual({ sessions: [], total: 0, cwds: [] });
  });

  it('surfaces new and legacy mlx delegate sessions with origin delegate while keeping generic and personal headless hidden', () => {
    const modernId = id(0x40);
    const legacyId = id(0x41);
    const otherHeadlessId = id(0x42);
    const linkedPromptId = id(0x43);

    const writeHeadless = (
      targetHome: string,
      sid: string,
      agentName: string,
      updatedAt: string,
      prompt?: string,
    ): string => {
      const dir = join(targetHome, 'sessions', PROJ, sid);
      mkdirSync(dir, { recursive: true });
      writeFileSync(
        join(dir, 'summary.json'),
        JSON.stringify({
          info: { id: sid, cwd: '/Users/dev/proj' },
          session_summary: `Task ${sid.slice(-2)}`,
          created_at: updatedAt,
          updated_at: updatedAt,
          num_messages: 2,
          current_model_id: 'Qwen3.8-27B-UD-Q4_K_M',
          agent_name: agentName,
          session_kind: 'headless',
        }),
      );
      if (prompt !== undefined) writeFileSync(join(dir, 'system_prompt.txt'), prompt);
      return dir;
    };

    const modernDir = writeHeadless(home, modernId, DELEGATE_AGENT_NAME, '2026-10-22T10:00:00Z');
    const legacyDir = writeHeadless(
      home,
      legacyId,
      'grok-build-plan',
      '2026-10-21T10:00:00Z',
      `\n  ${DELEGATE_PROMPT_PREFIX}\nStay within src/.`,
    );
    const otherDir = writeHeadless(
      home,
      otherHeadlessId,
      'grok-build-plan',
      '2026-10-21T09:00:00Z',
      'You are a generic headless assistant.',
    );
    const linkedDir = writeHeadless(home, linkedPromptId, 'grok-build-plan', '2026-10-21T08:00:00Z');
    symlinkSync(join(legacyDir, 'system_prompt.txt'), join(linkedDir, 'system_prompt.txt'));
    for (const dir of [modernDir, legacyDir, otherDir, linkedDir]) setMtimes(dir, NOW - DAY);

    const r = reader();
    const list = r.list({ limit: 500 });
    expect(list.sessions.map((s) => [s.id, s.origin])).toEqual([
      [modernId, 'delegate'],
      [legacyId, 'delegate'],
      [M, 'agent'],
      [P, 'agent'],
      [F, 'agent'],
    ]);
    // Generic headless fixture H, non-delegate prompt headless, and symlinked prompt stay hidden.
    const listedIds = new Set(list.sessions.map((s) => s.id));
    expect(listedIds.has(H)).toBe(false);
    expect(listedIds.has(otherHeadlessId)).toBe(false);
    expect(listedIds.has(linkedPromptId)).toBe(false);

    // Detail carries origin: 'delegate' and keeps resumeCommand intact.
    const modernDetail = r.detail(modernId)!;
    expect(modernDetail.session).toMatchObject({ id: modernId, origin: 'delegate', kind: 'headless' });
    expect(modernDetail.resumeCommand).toBe(`cd '/Users/dev/proj' && mlx agent --resume ${modernId}`);
    expect(r.detail(legacyId)!.session).toMatchObject({ id: legacyId, origin: 'delegate', kind: 'headless' });

    // Legacy system_prompt.txt probe is cached by (mtime, size) and refreshes when either changes.
    const promptPath = join(legacyDir, 'system_prompt.txt');
    const originalPrompt = readFileSync(promptPath, 'utf8');
    // Same size, same mtime: cached true verdict is reused.
    writeFileSync(promptPath, 'X'.repeat(Buffer.byteLength(originalPrompt, 'utf8')));
    utimesSync(promptPath, new Date(NOW - DAY), new Date(NOW - DAY));
    expect(r.list({ limit: 500 }).sessions.some((s) => s.id === legacyId)).toBe(true);
    // Moving mtime invalidates cache and re-reads the changed prompt.
    utimesSync(promptPath, new Date(NOW - DAY + 1000), new Date(NOW - DAY + 1000));
    expect(r.list({ limit: 500 }).sessions.some((s) => s.id === legacyId)).toBe(false);

    // Personal and Chat readers NEVER surface headless delegate sessions.
    for (const nonAgentOrigin of ['personal', 'chat'] as const) {
      const otherReader = reader({ origin: nonAgentOrigin });
      const otherListed = new Set(otherReader.list({ limit: 500 }).sessions.map((s) => s.id));
      expect(otherListed.has(modernId)).toBe(false);
      expect(otherListed.has(legacyId)).toBe(false);
      expect(otherReader.detail(modernId)!.session.origin).toBe(nonAgentOrigin);
    }
  });
});

describe('AgentSessionsReader.detail', () => {
  it('carries the last _meta.totalTokens of updates.jsonl as the context use, absent when no line has one', () => {
    expect(reader().detail(P)!.contextUsed).toBe(2371);
    expect(reader().detail(M)!).not.toHaveProperty('contextUsed');
  });

  it('links subagent children from meta.json, across cwd folders', () => {
    const detail = reader().detail(P)!;
    expect(detail.session.subagents).toEqual([
      {
        id: C1,
        title: 'Trace the decode loop',
        type: 'general-purpose',
        description: 'Trace the decode loop',
        status: 'completed',
        model: 'Qwen3.8-27B-UD-Q4_K_M',
        exists: true,
      },
      {
        id: C2,
        title: 'Trace paged attention',
        type: 'codex:codex-rescue',
        description: 'Trace paged attention',
        status: 'running',
        model: 'Qwen3.8-27B-UD-Q4_K_M',
        exists: true,
      },
      {
        id: GONE,
        title: 'Deleted child',
        type: 'general-purpose',
        description: 'Deleted child',
        status: 'failed',
        model: 'Qwen3.8-27B-UD-Q4_K_M',
        exists: false,
      },
    ]);
    expect(detail.session).toMatchObject({
      gitRoot: '/Users/dev/proj/',
      headCommit: 'e5282a8dccf1636e62b5df12e79a7b18f63d5af1',
      remotes: ['git@example.com:dev/proj.git'],
      agentName: 'grok-build-plan',
      reasoningEffort: null,
      lastTurnSummary: 'Planned the work',
      parent: null,
    });
    expect(detail.transcript.length).toBeGreaterThan(0);
    expect(detail.turns).toHaveLength(2);
    expect(detail.transcriptError).toBeUndefined();
  });

  it('subagentCount is every nested child delete would remove, not the direct meta links', () => {
    rmSync(sessionDir(PROJ, G), { recursive: true });
    const r = reader();
    // Direct links are C1, C2 and the missing GONE; G under C1 is now gone too.
    expect(r.list().sessions.find((s) => s.id === P)!.subagentCount).toBe(2);
    expect(r.detail(C1)!.session.subagentCount).toBe(0);
    expect(deleteSession(r, P).deleted).toEqual([P, C1, C2]);
  });

  it('marks each transcript subagent row with whether its child session exists', () => {
    rmSync(sessionDir(PROJ, C1), { recursive: true });
    const rows = reader()
      .detail(P)!
      .transcript.filter((e) => e.kind === 'subagent')
      .map((e) => [e.childId, e.exists]);
    expect(rows).toEqual([
      [C1, false],
      [C2, true],
    ]);
  });

  it('serves hidden children with a parent link; resumed subagents do not claim their source as parent', () => {
    const r = reader();
    expect(r.detail(C1)!.session).toMatchObject({
      kind: 'subagent',
      parentId: P,
      parent: { id: P, title: 'Research the project layout' },
    });
    expect(r.detail(C1)!.session.subagents.map((s) => s.id)).toEqual([G]);
    expect(r.detail(G)!.session.parent).toEqual({ id: C1, title: 'Trace the decode loop' });
    expect(r.detail(C2)!.session.parentId).toBe(P);
    expect(r.detail(O)!.session.parent).toBeNull();
    expect(r.detail(R)!.session.parent).toBeNull();
    expect(r.detail(F)!.session.parent).toEqual({ id: P, title: 'Research the project layout' });
  });

  it('marks a missing fork parent with a null title', () => {
    rmSync(sessionDir(PROJ, P), { recursive: true });
    expect(reader().detail(F)!.session.parent).toEqual({ id: P, title: null });
  });

  it('returns null for unknown and ambiguous ids', () => {
    const r = reader();
    expect(r.detail('nope')).toBeNull();
    expect(r.detail(D)).toBeNull();
  });

  it('reports an unreadable transcript without failing the detail', () => {
    const updates = join(sessionDir(PROJ, P), 'updates.jsonl');
    rmSync(updates);
    mkdirSync(updates);
    const detail = reader().detail(P)!;
    expect(detail.transcript).toEqual([]);
    expect(detail.transcriptError).toBe('updates.jsonl is not a regular file');
    expect(detail.session.tokens).toBeNull();
  });

  it('a session without updates.jsonl has an empty transcript', () => {
    const detail = reader().detail(F)!;
    expect(detail.transcript).toEqual([]);
    expect(detail.turns).toEqual([]);
    expect(detail.transcriptError).toBeUndefined();
  });

  // Mutation: read every session without `helper` → the parent's message in the helper's own log is a note.
  it("a bare user chunk in an open turn is a note in a session, and stays a message in a helper's own session", () => {
    const T0 = 1_800_000_000_000;
    const parentId = '01b40000-0000-7000-8000-000000000000';
    const childId = '01b40000-0000-7000-8000-000000000001';
    const bare: EventLine = {
      at: T0 + 20,
      update: {
        sessionUpdate: 'user_message_chunk',
        content: { type: 'text', text: 'use pnpm' },
        _meta: { modelId: 'm' },
      },
    };
    const lines = [userLine(T0, 'Add left-pad'), answerLine(T0 + 10, 'Working'), bare, bare, turnLine(T0 + 40, 40)];
    writeSession(home, { id: parentId, lines });
    writeSession(home, { id: childId, lines, parent: { id: parentId, status: 'completed', description: 'Add it' } });
    setMtimes(home, NOW - DAY);
    const r = reader();
    const users = (sid: string) =>
      r.detail(sid)!.transcript.flatMap((e) => (e.kind === 'user' ? [[e.text, e.note === true] as const] : []));
    expect(users(childId)).toEqual([
      ['Add left-pad', false],
      ['use pnpm', false],
      ['use pnpm', false],
    ]);
    expect(users(parentId)).toEqual([
      ['Add left-pad', false],
      ['use pnpm', true],
    ]);
    expect(users(childId)).toEqual([
      ['Add left-pad', false],
      ['use pnpm', false],
      ['use pnpm', false],
    ]);
  });

  // Mutation: the command keeps `GROK_HOME=` (grok-build's home; `mlx agent` reads `MLX_AGENT_HOME`) → red.
  it('builds the resume command', () => {
    expect(reader().detail(P)!.resumeCommand).toBe(`cd '/Users/dev/proj' && mlx agent --resume ${P}`);
    expect(reader({ defaultAgentHome: '/nonexistent/.mlx-agent' }).detail(P)!.resumeCommand).toBe(
      `cd '/Users/dev/proj' && MLX_AGENT_HOME='${home}' mlx agent --resume ${P}`,
    );
  });
});

describe('liveness', () => {
  it('a registered live pid makes the session and every subagent descendant live', () => {
    register([{ session_id: P, pid: LIVE_PID }]);
    const r = reader();
    expect(r.list().sessions.find((s) => s.id === P)!.live).toBe(true);
    expect(r.liveness(P, true)).toEqual({ live: true, reason: 'registered', sessionId: P });
    expect(r.liveness(C2, true)).toEqual({ live: true, reason: 'registered', sessionId: P });
    expect(r.liveness(G, true)).toEqual({ live: true, reason: 'registered', sessionId: P });
    expect(r.detail(G)!.session.live).toBe(true);
    expect(r.liveness(M, true).live).toBe(false);
  });

  it('ignores registry entries whose pid is dead', () => {
    register([{ session_id: P, pid: LIVE_PID + 1 }]);
    expect(reader().liveness(P, true).live).toBe(false);
  });

  it('a corrupt registry fails closed only for write guards', () => {
    writeFileSync(join(home, 'active_sessions.json'), '[{"session_id": ');
    const r = reader();
    expect(r.liveness(M, true)).toEqual({ live: true, reason: 'registry-unreadable', sessionId: M });
    expect(r.liveness(M, false).live).toBe(false);
    expect(r.list().sessions.every((s) => !s.live)).toBe(true);
  });

  it('any file written in the last 30 s counts, not only summary/updates', () => {
    const events = join(sessionDir('%2FUsers%2Fdev%2Fother', M), 'events.jsonl');
    writeFileSync(events, '{}\n');
    utimesSync(events, new Date(NOW - 10_000), new Date(NOW - 10_000));
    expect(reader().liveness(M, true)).toEqual({ live: true, reason: 'recent-write', sessionId: M });
    utimesSync(events, new Date(NOW - 31_000), new Date(NOW - 31_000));
    expect(reader().liveness(M, true).live).toBe(false);
  });

  it('an unterminated turn written in the last 10 minutes counts', () => {
    const dir = sessionDir('%2Ftmp%2Fscratch', H);
    setMtimes(dir, NOW - 5 * 60_000);
    expect(reader().liveness(H, true)).toEqual({ live: true, reason: 'open-turn', sessionId: H });
    setMtimes(dir, NOW - 11 * 60_000);
    expect(reader().liveness(H, true).live).toBe(false);
    // A terminated turn this recent is not live.
    setMtimes(sessionDir(PROJ, P), NOW - 5 * 60_000);
    expect(reader().liveness(P, true).live).toBe(false);
  });

  it('an unterminated turn behind an unparsable transcript counts for write guards only', () => {
    const dir = sessionDir('%2Ftmp%2Fscratch', H);
    // Sparse: stat says too large to parse, nothing is written.
    truncateSync(join(dir, 'updates.jsonl'), MAX_UPDATES_BYTES + 1);
    setMtimes(dir, NOW - 2 * 60_000);
    expect(reader().liveness(H, true)).toEqual({ live: true, reason: 'open-turn', sessionId: H });
    expect(reader().liveness(H, false).live).toBe(false);
    expect(() => deleteSession(reader(), H)).toThrow('turn in progress');
    expect(existsSync(dir)).toBe(true);
    // Idle past the open-turn window, it can be deleted like a parsed one.
    setMtimes(dir, NOW - 11 * 60_000);
    expect(reader().liveness(H, true).live).toBe(false);
  });

  it('a parent whose summary does not parse still guards its subagent chain', () => {
    writeFileSync(join(sessionDir(PROJ, P), 'summary.json'), '{"info": ');
    register([{ session_id: P, pid: LIVE_PID }]);
    const r = reader();
    expect(r.scan().sessions.has(P)).toBe(false);
    expect(r.liveness(C1, true)).toEqual({ live: true, reason: 'registered', sessionId: P });
    expect(r.liveness(G, true)).toEqual({ live: true, reason: 'registered', sessionId: P });
    expect(r.liveness(G, false)).toEqual({ live: true, reason: 'registered', sessionId: P });
    expect(() => renameSession(r, G, 'Renamed')).toThrow('open in a running mlx agent (via parent');
    expect(() => deleteSession(r, C1)).toThrow('open in a running mlx agent (via parent');
    expect(existsSync(sessionDir(PROJ, C1))).toBe(true);
    expect(existsSync(sessionDir(PROJ, G))).toBe(true);

    // Unregistered, the parent's state is unknowable: guards refuse, display does not claim live.
    rmSync(join(home, 'active_sessions.json'));
    expect(r.liveness(G, true)).toEqual({ live: true, reason: 'ancestry-unknown', sessionId: P });
    expect(r.liveness(G, false).live).toBe(false);
    expect(() => deleteSession(r, C1)).toThrow('spawned by');
    expect(() => deleteSession(r, C1)).toThrow('summary cannot be read');
    expect(existsSync(sessionDir(PROJ, G))).toBe(true);
  });

  it('a session folder that cannot be listed fails every write guard closed', () => {
    const subagents = join(sessionDir(PROJ, P), 'subagents');
    chmodSync(subagents, 0o000);
    try {
      const r = reader();
      expect(r.scan().unreadable).toEqual([subagents]);
      expect(r.liveness(M, true)).toEqual({ live: true, reason: 'ancestry-unknown', sessionId: M });
      expect(r.liveness(M, false).live).toBe(false);
      expect(() => deleteSession(r, G)).toThrow('cannot be listed');
      expect(existsSync(sessionDir(PROJ, G))).toBe(true);
    } finally {
      chmodSync(subagents, 0o755);
    }
  });

  it('readActiveRegistry: missing or empty file is an empty registry', () => {
    expect(readActiveRegistry(home)).toEqual({ ok: true, ids: new Set() });
    writeFileSync(join(home, 'active_sessions.json'), '');
    expect(readActiveRegistry(home)).toEqual({ ok: true, ids: new Set() });
    writeFileSync(join(home, 'active_sessions.json'), '{}');
    expect(readActiveRegistry(home).ok).toBe(false);
  });

  it('isPidAlive probes with signal 0', () => {
    expect(isPidAlive(process.pid)).toBe(true);
    expect(isPidAlive(0)).toBe(false);
    expect(isPidAlive(-1)).toBe(false);
    expect(isPidAlive(1.5)).toBe(false);
  });

  it('newestFileMtimeMs ignores subdirectories and symlinks', () => {
    const dir = sessionDir(PROJ, P);
    utimesSync(join(dir, 'subagents'), new Date(NOW), new Date(NOW));
    symlinkSync(join(home, 'active_sessions.json'), join(dir, 'link'));
    expect(newestFileMtimeMs(dir)).toBe(NOW - DAY);
    expect(newestFileMtimeMs(join(dir, 'missing'))).toBeNull();
  });
});

describe('deleteSession', () => {
  const OTHER = '%2FUsers%2Fdev%2Fother';
  const WORKTREE = '%2FUsers%2Fdev%2F.mlx-agent%2Fworktrees%2Fproj%2Fsubagent-01a20000-0000-7000-8000-00000000000c';

  function tombstones(): string[] {
    const root = join(home, 'sessions');
    return readdirSync(root).flatMap((cwd) => {
      try {
        return readdirSync(join(root, cwd))
          .filter((n) => n.startsWith(TOMBSTONE_PREFIX))
          .map((n) => join(root, cwd, n));
      } catch {
        return [];
      }
    });
  }

  it('a folder that cannot be fully removed is already gone from every scan, and a later delete finishes it', () => {
    const assets = join(sessionDir(OTHER, M), 'assets');
    mkdirSync(assets);
    writeFileSync(join(assets, 'image.png'), 'x');
    setMtimes(home, NOW - DAY);
    chmodSync(assets, 0o000);
    const r = reader();
    try {
      expect(deleteSession(r, M)).toEqual({ deleted: [M] });
      expect(existsSync(sessionDir(OTHER, M))).toBe(false);
      const left = tombstones();
      expect(left).toHaveLength(1);
      expect(existsSync(join(left[0]!, 'summary.json'))).toBe(false);
      expect(r.scan().sessions.has(M)).toBe(false);
      expect(r.scan().unreadable).toEqual([]);
      expect(r.list().sessions.map((s) => s.id)).not.toContain(M);
      expect(sweepTombstones(r.sessionsRoot)).toEqual(left);
    } finally {
      for (const t of tombstones()) chmodSync(join(t, 'assets'), 0o755);
      if (existsSync(assets)) chmodSync(assets, 0o755);
    }
    // Any later delete retries the leftover.
    expect([...deleteSession(r, P).deleted].sort()).toEqual([P, C1, C2, G].sort());
    expect(tombstones()).toEqual([]);
  });

  it('a rename that fails part way keeps the requested session and the failed folder whole', () => {
    const worktree = join(home, 'sessions', WORKTREE);
    chmodSync(worktree, 0o555);
    const r = reader();
    let error: unknown;
    try {
      // Deepest first: G goes, C2 cannot be renamed, C1 and P are never touched.
      deleteSession(r, P);
    } catch (err) {
      error = err;
    } finally {
      chmodSync(worktree, 0o755);
    }
    expect(existsSync(sessionDir(PROJ, G))).toBe(false);
    expect(existsSync(join(sessionDir(WORKTREE, C2), 'summary.json'))).toBe(true);
    const message = (error as Error).message;
    const head = message.indexOf(`Could not delete session ${C2}`);
    expect(head).toBeGreaterThanOrEqual(0);
    expect(message.indexOf(`already deleted: ${G}`, head)).toBeGreaterThan(head);
    expect(tombstones()).toEqual([]);
    const index = r.scan();
    for (const sid of [P, C1, C2]) expect(index.sessions.has(sid)).toBe(true);
    expect(r.list().sessions.map((s) => s.id)).toContain(P);
    expect(r.detail(C1)!.session.subagents.map((s) => [s.id, s.exists])).toEqual([[G, false]]);

    expect([...deleteSession(r, P).deleted].sort()).toEqual([P, C1, C2].sort());
    for (const [folder, sid] of [
      [PROJ, P],
      [PROJ, C1],
      [WORKTREE, C2],
    ] as const) {
      expect(existsSync(sessionDir(folder, sid))).toBe(false);
    }
  });

  it('a crash after the child renames leaves the parent indexed and the tombstones to the next delete', () => {
    // What a delete of P that died after renaming G and C2 leaves on disk.
    const projDir = join(home, 'sessions', PROJ);
    const gTomb = join(projDir, `${TOMBSTONE_PREFIX}g`);
    const c2Tomb = join(home, 'sessions', WORKTREE, `${TOMBSTONE_PREFIX}c2`);
    renameSync(sessionDir(PROJ, G), gTomb);
    renameSync(sessionDir(WORKTREE, C2), c2Tomb);
    // Look-alikes the sweep must leave alone.
    const outside = mkdtempSync(join(tmpdir(), 'grok-outside-'));
    writeFileSync(join(outside, 'keep.txt'), 'keep');
    symlinkSync(outside, join(projDir, `${TOMBSTONE_PREFIX}link`));
    writeFileSync(join(projDir, `${TOMBSTONE_PREFIX}file`), 'x');
    try {
      const r = reader();
      const index = r.scan();
      expect(index.sessions.has(G)).toBe(false);
      expect(index.sessions.has(C2)).toBe(false);
      expect(index.unreadable).toEqual([]);
      expect(r.list().sessions.map((s) => s.id)).toContain(P);
      expect(r.liveness(P, true).live).toBe(false);

      expect([...deleteSession(r, P).deleted].sort()).toEqual([P, C1].sort());
      expect(existsSync(gTomb)).toBe(false);
      expect(existsSync(c2Tomb)).toBe(false);
      expect(readFileSync(join(outside, 'keep.txt'), 'utf8')).toBe('keep');
      expect(lstatSync(join(projDir, `${TOMBSTONE_PREFIX}link`)).isSymbolicLink()).toBe(true);
      expect(existsSync(join(projDir, `${TOMBSTONE_PREFIX}file`))).toBe(true);
    } finally {
      rmSync(outside, { recursive: true, force: true });
    }
  });
});

describe('AgentSessionsReader.timeline', () => {
  const childUpdates = () => join(sessionDir(PROJ, C1), 'updates.jsonl');
  /** Child C1's events moved inside its run (spawn 279070, return 279072). */
  function childInsideRun(answerAt = 1791643279071): void {
    writeFileSync(
      childUpdates(),
      eventsText(C1, [
        userLine(1791643279070, 'Trace it'),
        answerLine(answerAt, 'Done'),
        turnLine(1791643279072, 2, 50),
      ]),
    );
    setMtimes(sessionDir(PROJ, C1), NOW - DAY);
  }
  const laneOf = (r: AgentSessionsReader, childId: string) => {
    const timeline = r.timeline(P, 1);
    if (timeline === null || timeline === 'no-turn') throw new Error('no timeline');
    return {
      lane: timeline.lanes.find((l) => l.id === childId)!,
      spans: timeline.spans.filter((s) => s.lane === childId),
    };
  };

  it('returns null for an unknown or ambiguous id and no-turn past the last turn', () => {
    const r = reader();
    expect(r.timeline(id(0x99), 1)).toBeNull();
    expect(r.timeline(D, 1)).toBeNull();
    expect(r.timeline(P, 3)).toBe('no-turn');
    expect(r.timeline(P, 2)).toMatchObject({ turn: 2, turns: 2, open: false, live: false, asOfMs: NOW });
  });

  it('a child folder that is gone is missing; a child without events or with an empty file is empty', () => {
    expect(laneOf(reader(), C2).lane).toMatchObject({ noSteps: 'empty', sessionId: C2 });
    writeFileSync(
      join(home, 'sessions', '%2FUsers%2Fdev%2F.mlx-agent%2Fworktrees%2Fproj%2Fsubagent-' + C2, C2, 'updates.jsonl'),
      '',
    );
    expect(laneOf(reader(), C2).lane.noSteps).toBe('empty');
    rmSync(sessionDir(PROJ, C1), { recursive: true });
    expect(laneOf(reader(), C1).lane).toMatchObject({ noSteps: 'missing', sessionId: null });
  });

  it('refuses a child file over the size cap without reading it', () => {
    chmodSync(childUpdates(), 0o000);
    try {
      expect(laneOf(reader({ maxTimelineChildBytes: 1024 }), C1).lane).toMatchObject({
        noSteps: 'too-large',
        fileBytes: 1406,
      });
      expect(laneOf(reader(), C1).lane).toMatchObject({ noSteps: 'unreadable', fileBytes: null });
    } finally {
      chmodSync(childUpdates(), 0o644);
    }
  });

  it('reuses a child digest while its stamp holds and refreshes it when the file grows', () => {
    childInsideRun();
    const r = reader();
    const first = laneOf(r, C1);
    expect(first.lane).toMatchObject({ noSteps: null, tokenReports: [{ atMs: 50, tokens: 50 }] });
    expect(first.spans.map((s) => s.kind)).toEqual(['wait', 'generate']);
    // Same size, same mtime: the answer moved out of the run, but the cached digest is served.
    const text = readFileSync(childUpdates(), 'utf8');
    writeFileSync(childUpdates(), text.replace('1791643279071', '1791643279099'));
    setMtimes(sessionDir(PROJ, C1), NOW - DAY);
    expect(laneOf(r, C1).spans.map((s) => s.kind)).toEqual(['wait', 'generate']);
    appendFileSync(childUpdates(), '\n');
    setMtimes(sessionDir(PROJ, C1), NOW - DAY);
    const grown = laneOf(r, C1);
    expect(grown.spans).toEqual([]);
    expect(grown.lane).toMatchObject({ noSteps: null, tokenReports: [{ atMs: 50, tokens: 50 }] });
  });

  it('child event files never push the parent out of the transcript cache', () => {
    const T0 = 1_800_000_000_000;
    const kids = ['k1', 'k2', 'k3', 'k4', 'k5'].map(
      (k) => `01b20000-0000-7000-8000-0000000000${k.slice(1).padStart(2, '0')}`,
    );
    const parentId = '01b20000-0000-7000-8000-000000000000';
    const lines = [userLine(T0, 'Plan the work')];
    kids.forEach((kid, i) => lines.push(spawnedLine(T0 + 10 + i, kid, `Part ${String(i)}`)));
    kids.forEach((kid, i) => lines.push(finishedLine(T0 + 50 + i, kid)));
    lines.push(answerLine(T0 + 60, 'All parts done'), turnLine(T0 + 70, 70));
    const parentDir = writeSession(home, { id: parentId, lines });
    kids.forEach((kid, i) =>
      writeSession(home, {
        id: kid,
        lines: [userLine(T0 + 10 + i, 'Do a part'), answerLine(T0 + 20 + i, 'Part done'), turnLine(T0 + 30 + i, 20)],
        parent: { id: parentId, status: 'completed', description: `Part ${String(i)}` },
      }),
    );
    setMtimes(home, NOW - DAY);
    const r = reader();
    expect(r.detail(parentId)!.transcript[0]).toMatchObject({ text: 'Plan the work' });
    const timeline = r.timeline(parentId, 1);
    expect(
      timeline !== null && timeline !== 'no-turn' && timeline.lanes.filter((l) => l.noSteps === null),
    ).toHaveLength(6);
    const updates = join(parentDir, 'updates.jsonl');
    writeFileSync(updates, readFileSync(updates, 'utf8').replace('Plan the work', 'PLAN THE WORK'));
    setMtimes(parentDir, NOW - DAY);
    expect(r.detail(parentId)!.transcript[0]).toMatchObject({ text: 'Plan the work' });
  });

  it('reads sibling events.jsonl for main and child lanes and refreshes when it grows', () => {
    const T0 = 1_800_000_000_000;
    const iso = (d: number) => new Date(T0 + d).toISOString();
    const sid = '01b30000-0000-7000-8000-000000000000';
    const dir = writeSession(home, {
      id: sid,
      lines: [userLine(T0, 'Explain it'), answerLine(T0 + 50_000, 'Done'), turnLine(T0 + 50_500, 50_500)],
    });
    const evPath = join(dir, 'events.jsonl');
    writeFileSync(
      evPath,
      `${[
        JSON.stringify({ ts: iso(10), type: 'phase_changed', phase: 'waiting_for_model' }),
        JSON.stringify({ ts: iso(10_000), type: 'first_token' }),
        JSON.stringify({ ts: iso(10_000), type: 'phase_changed', phase: 'streaming_text' }),
        JSON.stringify({ ts: iso(50_000), type: 'phase_changed', phase: 'streaming_text' }),
        JSON.stringify({ ts: iso(50_400), type: 'turn_ended', outcome: 'completed' }),
      ].join('\n')}\n`,
    );
    setMtimes(dir, NOW - DAY);
    const r = reader();
    const first = r.timeline(sid, 1);
    if (first === null || first === 'no-turn') throw new Error('no timeline');
    expect(first.spans.map((s) => [s.kind, s.startMs, s.endMs])).toEqual([
      ['wait', 0, 10_000],
      ['generate', 10_000, 50_000],
    ]);
    // Growing events.jsonl busts the stamp cache even when updates.jsonl is untouched.
    writeFileSync(
      evPath,
      `${[
        JSON.stringify({ ts: iso(10), type: 'phase_changed', phase: 'waiting_for_model' }),
        JSON.stringify({ ts: iso(5_000), type: 'first_token' }),
        JSON.stringify({ ts: iso(5_000), type: 'phase_changed', phase: 'streaming_reasoning' }),
        JSON.stringify({ ts: iso(20_000), type: 'phase_changed', phase: 'streaming_reasoning' }),
        JSON.stringify({ ts: iso(20_100), type: 'phase_changed', phase: 'streaming_text' }),
        JSON.stringify({ ts: iso(50_000), type: 'phase_changed', phase: 'streaming_text' }),
        JSON.stringify({ ts: iso(50_400), type: 'turn_ended', outcome: 'completed' }),
      ].join('\n')}\n`,
    );
    setMtimes(dir, NOW - DAY);
    const second = r.timeline(sid, 1);
    if (second === null || second === 'no-turn') throw new Error('no timeline');
    expect(second.spans.map((s) => [s.kind, s.kind === 'generate' ? s.phase : null, s.startMs, s.endMs])).toEqual([
      ['wait', null, 0, 5_000],
      ['generate', 'reasoning', 5_000, 20_000],
      ['generate', 'answer', 20_100, 50_000],
    ]);
  });
});

describe('AgentSessionsReader titles', () => {
  const T0 = 1_800_000_000_000;
  const sid = (n: number) => `01c20000-0000-7000-8000-${n.toString(16).padStart(12, '0')}`;

  it('a session the agent did not name is titled by its first prompt; an agent title wins', () => {
    const lines = [
      userLine(T0, '\n   Explain   the MLX\tallocator, please\nsecond line'),
      answerLine(T0 + 1, 'Sure'),
      turnLine(T0 + 2, 2),
    ];
    writeSession(home, { id: sid(1), title: '', lines });
    writeSession(home, { id: sid(2), title: 'Agent named it', lines });
    writeSession(home, { id: sid(3), title: '', lines: [] });
    const dir = writeSession(home, { id: sid(4), title: '', lines });
    const summary = JSON.parse(readFileSync(join(dir, 'summary.json'), 'utf8')) as Record<string, unknown>;
    writeFileSync(join(dir, 'summary.json'), JSON.stringify({ ...summary, num_messages: 0 }));
    setMtimes(home, NOW - DAY);
    const r = reader();
    const rows = new Map(r.list({ limit: 200 }).sessions.map((row) => [row.id, row.title]));
    expect(rows.get(sid(1))).toBe('Explain the MLX allocator, please');
    expect(rows.get(sid(2))).toBe('Agent named it');
    expect(rows.get(sid(3))).toBe('');
    expect(rows.has(sid(4))).toBe(false);
    expect(r.detail(sid(1))!.session.title).toBe('Explain the MLX allocator, please');
    expect(r.list({ q: 'mlx alloc' }).sessions.map((row) => row.id)).toEqual([sid(1)]);
  });
});

describe('resumeCommand', () => {
  it('single-quotes the cwd and odd ids', () => {
    expect(resumeCommand("/tmp/it's here", 'abc', '/h', '/h')).toBe(
      `cd '/tmp/it'\\''s here' && mlx agent --resume abc`,
    );
    expect(resumeCommand('/tmp', 'a b', '/h', '/h')).toBe(`cd '/tmp' && mlx agent --resume 'a b'`);
    expect(resumeCommand('/tmp', 'abc', "/x/'h", '/h')).toBe(
      `cd '/tmp' && MLX_AGENT_HOME='/x/'\\''h' mlx agent --resume abc`,
    );
  });
});

describe('AgentSessionsReader.detail: a workflow run with its state.json', () => {
  const RUN_FIXTURES = fileURLToPath(new URL('./fixtures/workflow-run/', import.meta.url));
  const PARENT = '01a2167d-b0e0-79b0-b308-cddf84241628';
  const RUN = 'wf_01a2168534c27fd1a477edb6fad7b0a4';
  type Run = Extract<TranscriptEntry, { kind: 'workflow' }>;
  type Json = Record<string, unknown>;
  /** The real run's parent lines up to the spawns of its second step: the stored roster is the first step's four. */
  const midRun = (): string => {
    const lines = splitCompleteLines(readFileSync(join(RUN_FIXTURES, 'parent.jsonl'), 'utf8'));
    return `${lines.slice(0, lines.findIndex((l) => l.includes('"description":"verify:claims"')) + 1).join('\n')}\n`;
  };
  const endState = (): Json => JSON.parse(readFileSync(join(RUN_FIXTURES, 'state.json'), 'utf8')) as Json;
  /** The end state moved back to `revision`, in `phase`, with the first `agents` roster rows still running. */
  const stateAt = (revision: number, phase: string, agents: number, detail?: string): string => {
    const doc = endState();
    const state = doc.state as Json;
    const phases = (state.phases as Json[]).map((p, i) => (i === 1 && detail !== undefined ? { ...p, detail } : p));
    const roster = (state.agents as Json[]).slice(0, agents);
    return JSON.stringify({
      ...doc,
      state: {
        ...state,
        revision,
        status: 'active',
        current_phase: phase,
        phases,
        agents: roster,
        result_summary: undefined,
      },
    });
  };
  const write = (state: string): string => {
    const dir = writeSession(home, { id: PARENT, cwd: '/Users/dev/napi-rs', lines: null });
    writeFileSync(join(dir, 'updates.jsonl'), midRun());
    mkdirSync(join(dir, 'workflows', RUN), { recursive: true });
    writeFileSync(join(dir, 'workflows', RUN, 'state.json'), state);
    return dir;
  };
  const run = (r: AgentSessionsReader): Run =>
    r.detail(PARENT)!.transcript.find((e): e is Run => e.kind === 'workflow')!;

  // Mutations: always prefer the file → its older roster wins; build the list from the roster alone → the second
  // step's agents, in no roster yet, are not listed.
  it('a stale state.json loses to the stored update, a newer one wins; an agent in no roster is still listed', () => {
    const dir = write(stateAt(9, 'Recon', 2));
    const r = reader();
    const stale = run(r);
    expect(stale).toMatchObject({ revision: 14, currentPhase: 'Verify', agentsUsed: 4 });
    expect(stale.agents.map((a) => a.label)).toEqual([
      'track:fix-reality',
      'track:claims-check',
      'track:holes',
      'track:process',
    ]);
    expect(stale.phases.map((p) => p.detail)).toEqual([
      'four independent read-only tracks',
      'adversarial checks of the key claims',
      'final maintainer-ready report',
    ]);
    expect(stale.history?.filter((h) => h.event === 'log')).toHaveLength(3);
    const listed = (rows: ReturnType<typeof runAgents>) => rows.get(RUN)!.map((row) => row.label);
    expect(listed(runAgents(r.detail(PARENT)!.transcript))).toEqual([
      'track:process',
      'track:holes',
      'track:claims-check',
      'track:fix-reality',
      'verify:fix-vectors',
      'verify:claims',
    ]);

    writeFileSync(join(dir, 'workflows', RUN, 'state.json'), stateAt(19, 'Verify', 6));
    utimesSync(join(dir, 'workflows', RUN, 'state.json'), new Date(NOW), new Date(NOW));
    const newer = run(r);
    expect(newer).toMatchObject({ revision: 19, currentPhase: 'Verify', updatedTs: NOW });
    expect(newer.agents.map((a) => a.label).slice(4)).toEqual(['verify:fix-vectors', 'verify:claims']);
  });

  // Mutation: merge the file into the parse that is cached by the stamp of `updates.jsonl` → the second read
  // answers from the first file.
  it('a changed state.json with an unchanged updates.jsonl gives a fresh answer', () => {
    const dir = write(stateAt(15, 'Verify', 4, 'first words'));
    const r = reader();
    expect(run(r)).toMatchObject({ revision: 15 });
    expect(run(r).phases[1]!.detail).toBe('first words');
    const updates = lstatSync(join(dir, 'updates.jsonl'));
    writeFileSync(join(dir, 'workflows', RUN, 'state.json'), stateAt(16, 'Verify', 6, 'second words, longer'));
    expect(lstatSync(join(dir, 'updates.jsonl')).mtimeMs).toBe(updates.mtimeMs);
    expect(run(r)).toMatchObject({ revision: 16 });
    expect(run(r).phases[1]!.detail).toBe('second words, longer');
    rmSync(join(dir, 'workflows'), { recursive: true });
    expect(run(r)).toMatchObject({ revision: 14 });
    expect(run(r).history).toBeUndefined();
  });
});
