import { appendFileSync, cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { AgentSessionsReader } from '../src/agent-sessions/reader.js';
import { modelSwitchNote } from '../src/chat/agent/about.js';
import { promptParams } from '../src/chat/agent/profiles.js';
import { MODEL_NOTE_MARKER } from '../src/chat/attachment-rule.js';
import { openDashboardDb, type DashboardDb } from '../src/db/open.js';
import { collectSession, SnapshotTooLargeError, type SessionPick } from '../src/export/collect.js';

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
