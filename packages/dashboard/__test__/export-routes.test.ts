/**
 * Export for debug end to end through the runtime: a temp home seeded with a Work session (a provider key, the
 * inference token, the GitHub token, an email, the home folder, a private path, a command log, a subagent, a picture,
 * engine trace rows) and a Chat session. The zip is read back with `unzip` and with a small reader here.
 */

import { execFileSync } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { inflateRawSync } from 'node:zlib';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { ApiRequest } from '../src/api/context.js';
import { routeThreadFor } from '../src/api/dispatch.js';
import { handleReveal, readExportSaveBody, readRevealBody } from '../src/api/handlers/export.js';
import type { InferenceEndpoint } from '../src/chat/agent/endpoint.js';
import { MemorySecretStore, type SecretStore } from '../src/chat/providers/secrets.js';
import { exportName, saveFile } from '../src/export/export.js';
import { EXPORT_GROUPS } from '../src/export/types.js';
import type { ExportSaveResponse, ExportScanResponse } from '../src/export/types.js';
import { writeZip, ZipTooLargeError } from '../src/export/zip.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import { fakeGh, TOKEN as GH_TOKEN } from './helpers/fake-gh.js';

const USER = 'canaryuser';
const HOST = 'canary-host.local';
const INFERENCE_TOKEN = 'inference-token-LEAKCANARY-0123456789abcdef';
const EXA_KEY = 'exa-key-LEAKCANARY-0123456789abcdef';
const HF_TOKEN = 'hf_LeakCanaryHHHHHHHHHHHHHHHHHHHHHH123';
const EMAIL = 'ann.lee@example.com';
/** The message that names the exa key: a secret row there means the app read the key. */
const EXA_MESSAGE = 'I found the key';
const WORK_ID = '01b30000-0000-7000-8000-000000000001';
const CHILD_ID = '01b30000-0000-7000-8000-000000000002';
const CHAT_ID = '01b30000-0000-7000-8000-000000000003';
const T0 = 1_800_000_000_000;
const PNG = Buffer.from('89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489', 'hex').toString('base64');

let base: string;
let home: string;
let downloads: string;
let runtime: DashboardRuntime | undefined;
let revealed: string[];

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'dash-export-'));
  home = join(base, USER);
  downloads = join(base, 'out');
  mkdirSync(home, { recursive: true });
  revealed = [];
});

afterEach(async () => {
  await runtime?.close();
  runtime = undefined;
  rmSync(base, { recursive: true, force: true });
});

function write(path: string, text: string | Buffer): void {
  mkdirSync(join(path, '..'), { recursive: true });
  writeFileSync(path, text);
}

function line(sessionId: string, at: number, update: Record<string, unknown>): string {
  return JSON.stringify({
    timestamp: Math.floor(at / 1000),
    method: 'session/update',
    params: { sessionId, update, _meta: { agentTimestampMs: at } },
  });
}

function chunk(kind: string, text: string): Record<string, unknown> {
  return { sessionUpdate: kind, content: { type: 'text', text } };
}

function sessionDir(agentHome: string, cwd: string, id: string): string {
  return join(agentHome, 'sessions', encodeURIComponent(cwd), id);
}

function summary(id: string, cwd: string, extra: Record<string, unknown> = {}): string {
  return JSON.stringify({
    info: { id, cwd },
    session_summary: 'Fix the cache',
    created_at: '2027-01-15T08:00:00Z',
    updated_at: '2027-01-15T08:10:00Z',
    num_messages: 2,
    current_model_id: 'qwen3.5-27b',
    ...extra,
  });
}

/** A Work session with a secret in every file it has, a subagent, and a Chat session. */
function seed(): { agentHome: string; chatRoot: string } {
  const agentHome = join(home, '.mlx-agent');
  const chatRoot = join(home, '.mlx-node', 'chat');
  const cwd = join(home, 'work', 'proj');
  const dir = sessionDir(agentHome, cwd, WORK_ID);
  write(join(dir, 'summary.json'), summary(WORK_ID, cwd));
  write(
    join(dir, 'updates.jsonl'),
    [
      line(WORK_ID, T0, { ...chunk('user_message_chunk', `Fix it, mail ${EMAIL}`), _meta: { promptIndex: 0 } }),
      line(WORK_ID, T0 + 10, chunk('agent_message_chunk', 'I found the key exa-key-LEAK')),
      line(WORK_ID, T0 + 11, chunk('agent_message_chunk', 'CANARY-0123456789abcdef in your env.')),
      line(WORK_ID, T0 + 20, {
        sessionUpdate: 'tool_call',
        toolCallId: 'call_ABCDEFGHIJKLMNOPQRSTUV0123456789',
        title: 'bash',
        status: 'completed',
        rawInput: { command: `cat ${join(cwd, '.env')} /Volumes/ClientX/notes.txt` },
        content: [{ type: 'image', mimeType: 'image/png', data: PNG.repeat(4) }],
      }),
      line(WORK_ID, T0 + 30, {
        ...chunk('user_message_chunk', `token ${INFERENCE_TOKEN} on ${HOST}`),
        _meta: { promptIndex: 1 },
      }),
      'this line is not json, by canaryuser',
    ].join('\n') + '\n',
  );
  write(join(dir, 'chat_history.jsonl'), `${JSON.stringify({ role: 'user', content: `gh ${GH_TOKEN}` })}\n`);
  write(join(dir, 'system_prompt.txt'), `You run in ${cwd} for ${USER}.\n`);
  write(join(dir, 'prompt_context.json'), JSON.stringify({ files: { [join(cwd, 'a.ts')]: 1 }, hf: HF_TOKEN }));
  write(join(dir, 'events.jsonl'), `${JSON.stringify({ event: 'start', api_key: 'zz-776655-qq' })}\n`);
  write(join(dir, 'rewind_points.jsonl'), `${JSON.stringify({ at: 1 })}\n`);
  write(join(dir, 'signals.json'), JSON.stringify({ ok: true }));
  write(join(dir, 'session.lock'), 'locked');
  write(join(dir, 'terminal', 'cmd-1.log'), `$ env\nEXA=${EXA_KEY}\nHOME=${home}\n`);
  write(join(dir, 'terminal', 'cmd-2.log'), `${'x'.repeat(200)}\n`.repeat(2000));
  const childCwd = join(agentHome, 'worktrees', 'proj', `subagent-${CHILD_ID}`);
  const child = sessionDir(agentHome, childCwd, CHILD_ID);
  write(
    join(child, 'summary.json'),
    summary(CHILD_ID, childCwd, { session_kind: 'subagent', parent_session_id: WORK_ID }),
  );
  write(
    join(child, 'updates.jsonl'),
    `${line(CHILD_ID, T0 + 40, chunk('agent_message_chunk', `child saw ${EMAIL}`))}\n`,
  );
  write(
    join(dir, 'subagents', CHILD_ID, 'meta.json'),
    JSON.stringify({
      parent_session_id: WORK_ID,
      child_session_id: CHILD_ID,
      subagent_type: 'explore',
      status: 'completed',
    }),
  );
  write(join(chatRoot, 'conversations.json'), JSON.stringify({ version: 1, work: [{ id: WORK_ID, createdAt: T0 }] }));
  const chatCwd = join(chatRoot, 'chat-workspace');
  const chatDir = sessionDir(join(chatRoot, 'chat-agent'), chatCwd, CHAT_ID);
  write(join(chatDir, 'summary.json'), summary(CHAT_ID, chatCwd));
  write(join(chatDir, 'updates.jsonl'), `${line(CHAT_ID, T0, chunk('user_message_chunk', 'hello from chat'))}\n`);
  const trace = (traceId: string, session: string): string =>
    JSON.stringify({
      traceId,
      ts: T0 + 15,
      model: 'qwen3.5-27b',
      outcome: 'ok',
      finishReason: 'stop',
      durationMs: 1200,
      promptTokens: 900,
      clientSession: session,
      clientCall: 'turn',
      clientTurn: 0,
      coldRoot: join(home, '.cache'),
    });
  write(
    join(base, 'traces', '2027-01-15-1.jsonl'),
    `${trace('t1', WORK_ID)}\n${trace('t2', CHILD_ID)}\n${trace('t3', 'other')}\n`,
  );
  write(join(home, '.cache', 'huggingface', 'token'), `${HF_TOKEN}\n`);
  return { agentHome, chatRoot };
}

/** A key store that fails the reads of `only` (every provider when null) while `down` is set. */
class FlakyStore implements SecretStore {
  down = true;
  private readonly inner = new MemorySecretStore();
  private readonly only: string | null;
  constructor(only: string | null = null) {
    this.only = only;
  }
  get(id: Parameters<SecretStore['get']>[0]): Promise<string | null> {
    const fails = this.down && (this.only === null || this.only === id);
    return fails ? Promise.reject(new Error('keychain locked')) : this.inner.get(id);
  }
  set(id: Parameters<SecretStore['set']>[0], key: string): Promise<void> {
    return this.inner.set(id, key);
  }
  delete(id: Parameters<SecretStore['delete']>[0]): Promise<void> {
    return this.inner.delete(id);
  }
}

function start(
  reveal: boolean,
  keys: { secrets?: SecretStore; readEndpoint?: () => Promise<InferenceEndpoint | null> } = {},
): DashboardRuntime {
  const { agentHome, chatRoot } = seed();
  const secrets = keys.secrets ?? new MemorySecretStore();
  void secrets.set('exa', EXA_KEY);
  const endpoint: InferenceEndpoint = {
    version: 1,
    pid: process.pid,
    url: 'http://127.0.0.1:52114',
    token: INFERENCE_TOKEN,
    models: [],
  };
  runtime = createDashboardRuntime({
    dbPath: ':memory:',
    inProcessWorker: true,
    tracesDir: join(base, 'traces'),
    modelsDir: join(base, 'models'),
    agentHome,
    supervisorPath: join(base, 'supervisor.json'),
    chat: {
      tempRoots: [],
      root: chatRoot,
      homeDir: home,
      baseEnv: { HOME: home, PATH: '/usr/bin:/bin' },
      readEndpoint: keys.readEndpoint ?? (async () => endpoint),
      secrets,
    },
    systemOneHistoryPath: join(base, 'systemone.json'),
    github: fakeGh({}).deps,
    whatsNew: { version: '0.0.29' },
    exportDir: downloads,
    exportNames: { home, user: USER, host: HOST },
    ...(reveal ? { revealControl: (path: string) => revealed.push(path) } : {}),
  });
  return runtime;
}

async function scan(rt: DashboardRuntime, id = WORK_ID): Promise<ExportScanResponse> {
  await rt.ingestNow();
  await rt.call({ method: 'GET', path: '/api/github/auth' });
  const response = await rt.call({ method: 'POST', path: `/api/sessions/${id}/export/scan` });
  if (!response.ok) throw new Error(`${response.code}: ${response.message}`);
  return response.body as ExportScanResponse;
}

async function save(
  rt: DashboardRuntime,
  body: unknown,
  id = WORK_ID,
): Promise<{ ok: true; body: ExportSaveResponse } | { ok: false; code: string; reason?: string }> {
  const response = await rt.call({ method: 'POST', path: `/api/sessions/${id}/export`, body });
  if (!response.ok) return { ok: false, code: response.code, reason: response.reason };
  return { ok: true, body: response.body as ExportSaveResponse };
}

/** The entries of a zip, read from its central directory, each inflated. */
function readZip(zip: Buffer): Map<string, Buffer> {
  const out = new Map<string, Buffer>();
  const end = zip.length - 22;
  expect(zip.readUInt32LE(end)).toBe(0x06054b50);
  const count = zip.readUInt16LE(end + 10);
  let at = zip.readUInt32LE(end + 16);
  for (let i = 0; i < count; i++) {
    expect(zip.readUInt32LE(at)).toBe(0x02014b50);
    const method = zip.readUInt16LE(at + 10);
    const size = zip.readUInt32LE(at + 20);
    const nameLength = zip.readUInt16LE(at + 28);
    const local = zip.readUInt32LE(at + 42);
    const name = zip.subarray(at + 46, at + 46 + nameLength).toString('utf8');
    const localName = zip.readUInt16LE(local + 26);
    const localExtra = zip.readUInt16LE(local + 28);
    const body = zip.subarray(local + 30 + localName + localExtra, local + 30 + localName + localExtra + size);
    out.set(name, method === 8 ? inflateRawSync(body) : Buffer.from(body));
    at += 46 + nameLength;
  }
  return out;
}

function zipOf(path: string): Map<string, Buffer> {
  return readZip(readFileSync(path));
}

describe('export routes', () => {
  it('never takes the ids of the session for tokens: tool call log names and the ids in its history', async () => {
    const rt = start(false);
    const dir = sessionDir(join(home, '.mlx-agent'), join(home, 'work', 'proj'), WORK_ID);
    const ids = [0, 1, 2, 3, 4, 5].map(
      (n) => `toolu_${createHash('sha256').update(String(n)).digest('hex').slice(0, 32)}`,
    );
    const realToken = 'ghp_R3alLook1ngT0kenAAAA1111bbbb2222cccc';
    for (const id of ids) {
      write(
        join(dir, 'terminal', `${id}.log`),
        `$ npm test\nfull log: ${dir}/terminal/${id}.log\nsession ${WORK_ID} call ${id}\n`,
      );
    }
    write(
      join(dir, 'terminal', `${ids[0]}.log`),
      `$ curl\nfull log: terminal/${ids[0]}.log\nAuthorization: Bearer ${realToken}\n`,
    );
    write(
      join(dir, 'chat_history.jsonl'),
      ids
        .flatMap((id) => [
          JSON.stringify({ role: 'assistant', tool_calls: [{ id, type: 'function' }] }),
          JSON.stringify({ role: 'tool', tool_call_id: id, content: `ran it, see terminal/${id}.log` }),
        ])
        .join('\n') + '\n',
    );
    write(
      join(dir, 'events.jsonl'),
      ids.map((id) => JSON.stringify({ event: 'tool', toolCallId: id })).join('\n') + '\n',
    );
    const body = await scan(rt);
    const tokens = body.findings.filter((f) => f.kind === 'token');
    expect(tokens.map((f) => f.preview.includes('Bearer'))).toEqual([true]);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['conversation', 'agent', 'terminal'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    const all = [...files.values()].map((b) => b.toString('utf8')).join('\n');
    expect(all).not.toContain(realToken);
    for (const id of ids) expect(all).toContain(id);
    expect([...files.keys()]).toContain(`terminal/${ids[1]}.log`);
  });

  it('the session routes run on the worker, the reveal on the transport thread', () => {
    expect(routeThreadFor('POST', `/api/sessions/${WORK_ID}/export/scan`)).toBe('worker');
    expect(routeThreadFor('POST', `/api/sessions/${WORK_ID}/export`)).toBe('worker');
    expect(routeThreadFor('POST', '/api/app/reveal')).toBe('main');
  });

  it('scans: groups with sizes, findings with masked previews, the app secrets locked, no secret in the answer', async () => {
    const rt = start(false);
    const body = await scan(rt);
    expect(body.sessionId).toBe(WORK_ID);
    expect(body.subagents).toBe(1);
    expect(body.pictures).toBe(1);
    expect(body.personal).toEqual({ status: 'not-installed' });
    expect(body.check).toEqual({ model: null });
    expect(body.keys).toEqual({ complete: true });
    expect(body.model).toBe('qwen3.5-27b');
    const groups = Object.fromEntries(body.groups.map((g) => [g.id, g]));
    for (const id of ['conversation', 'metrics', 'trace', 'agent', 'terminal', 'subagents', 'setup', 'pictures']) {
      expect(groups[id]!.bytes).toBeGreaterThan(0);
    }
    const kinds = new Set(body.findings.map((f) => f.kind));
    for (const kind of ['secret', 'email', 'home', 'user', 'host', 'path', 'secret_field'])
      expect(kinds).toContain(kind);
    for (const f of body.findings) expect(f.locked).toBe(f.kind === 'secret');
    const email = body.findings.find((f) => f.kind === 'email')!;
    expect(email.where).toBe('Message 1');
    expect(email.groups).toEqual([['conversation'], ['subagents', 'conversation']]);
    const text = JSON.stringify(body);
    for (const secret of [EXA_KEY, INFERENCE_TOKEN, GH_TOKEN, HF_TOKEN, EMAIL, home])
      expect(text).not.toContain(secret);
  });

  it('saves a zip that unzip accepts: redacted, every JSON line parses, placeholders stable, lock files out', async () => {
    const rt = start(false);
    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['conversation', 'metrics', 'trace', 'agent', 'terminal', 'subagents', 'setup'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const { path, name, bytes, canReveal } = result.body;
    expect(canReveal).toBe(false);
    expect(path).toBe(join(downloads, name));
    expect(name.startsWith('portato-debug-')).toBe(true);
    expect(name.endsWith(`-${WORK_ID.slice(0, 8)}.zip`)).toBe(true);
    expect(execFileSync('unzip', ['-t', path]).toString()).toContain('No errors detected');
    const files = zipOf(path);
    expect(bytes).toBeGreaterThan(0);
    const names = [...files.keys()].sort();
    expect(names).toEqual(
      [
        'README.md',
        'manifest.json',
        'setup.json',
        'conversation/updates.jsonl',
        'conversation/chat_history.jsonl',
        'conversation/transcript.md',
        'agent/system_prompt.txt',
        'agent/prompt_context.json',
        'agent/events.jsonl',
        'agent/summary.json',
        'agent/rewind_points.jsonl',
        'agent/signals.json',
        'terminal/cmd-1.log',
        'terminal/cmd-2.log',
        'metrics/turns.json',
        'metrics/traces.jsonl',
        `subagents/${CHILD_ID}/conversation/updates.jsonl`,
        `subagents/${CHILD_ID}/conversation/transcript.md`,
        `subagents/${CHILD_ID}/metrics/turns.json`,
        `subagents/${CHILD_ID}/metrics/traces.jsonl`,
        `subagents/${CHILD_ID}/agent/summary.json`,
        `subagents/${CHILD_ID}/meta.json`,
      ].sort(),
    );
    const all = [...files.values()].map((b) => b.toString('utf8')).join('\n');
    for (const secret of [EXA_KEY, INFERENCE_TOKEN, GH_TOKEN, HF_TOKEN, EMAIL, home, USER, HOST, '/Volumes/ClientX']) {
      expect(all).not.toContain(secret);
    }
    expect(all).not.toContain('LEAKCANARY');
    expect(all).not.toContain('cold_root');
    for (const [file, data] of files) {
      if (!file.endsWith('.jsonl')) continue;
      const lines = data.toString('utf8').trimEnd().split('\n');
      for (const l of lines) {
        if (l.startsWith('this line is not json')) continue;
        expect(() => JSON.parse(l) as unknown, `${file}: ${l}`).not.toThrow();
      }
    }
    const updates = files.get('conversation/updates.jsonl')!.toString('utf8');
    const child = files.get(`subagents/${CHILD_ID}/conversation/updates.jsonl`)!.toString('utf8');
    expect(updates).toContain('[email_1]');
    expect(child).toContain('[email_1]');
    expect(updates).toContain('[secret_');
    expect(updates).toContain('[picture not exported]');
    expect(updates).toContain('this line is not json, by <user>');
    expect(files.get('terminal/cmd-1.log')!.toString('utf8')).toContain('HOME=~');
    const log2 = files.get('terminal/cmd-2.log')!.toString('utf8');
    expect(log2).toContain('[Portato cut');
    expect(log2.length).toBeLessThan(300 * 1024);
    const traces = files.get('metrics/traces.jsonl')!.toString('utf8').trimEnd().split('\n');
    expect(traces).toHaveLength(1);
    expect(JSON.parse(traces[0]!)).toMatchObject({ trace_id: 't1', client_session: WORK_ID, duration_ms: 1200 });
    const manifest = JSON.parse(files.get('manifest.json')!.toString('utf8')) as {
      files: Array<{ path: string; bytes: number; sha256: string }>;
      redactions: Record<string, number>;
    };
    expect(manifest.files.map((f) => f.path)).not.toContain('README.md');
    expect(manifest.redactions.secret).toBeGreaterThanOrEqual(4);
    const readme = files.get('README.md')!.toString('utf8');
    expect(readme).toContain('Read every file before you share this zip.');
    expect(readme).toContain('keys and tokens the app holds');
    expect(readme).toContain('The checks below cannot find everything.');
    expect(readme).toContain(
      '- Personal data scan (people, emails, phones, addresses; never keys or tokens): not run.',
    );
    expect(readme).toContain('The privacy filter model is not in the models folder.');
    expect(readme).toContain('- Model check: not run.');
    const setup = JSON.parse(files.get('setup.json')!.toString('utf8')) as {
      portato: string;
      session: { mode: string };
    };
    expect(setup.portato).toBe('0.0.29');
    expect(setup.session.mode).toBe('work');
  });

  it('keeps what the user keeps, never a locked secret; adds the agent rows; pictures only when picked', async () => {
    const rt = start(true);
    const body = await scan(rt);
    const email = body.findings.find((f) => f.kind === 'email')!;
    const secret = body.findings.find((f) => f.kind === 'secret')!;
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['conversation', 'pictures'],
      keep: [email.id, secret.id],
      extra: [{ text: 'Fix it', kind: 'codename' }],
      check: { model: 'qwen3.5-4b', share: 0.6 },
    });
    if (!result.ok) throw new Error(result.code);
    expect(result.body.canReveal).toBe(true);
    const files = zipOf(result.body.path);
    const readme = files.get('README.md')!.toString('utf8');
    expect(readme).toContain('qwen3.5-4b read 60% of the readable transcripts.');
    expect(readme).toContain('It did not read the raw records, the agent files or the command output.');
    const updates = files.get('conversation/updates.jsonl')!.toString('utf8');
    expect(updates).toContain(EMAIL);
    expect(updates).not.toContain('LEAKCANARY');
    expect(updates).toContain('[codename_1], mail');
    expect(updates).toContain('pictures/1.png');
    expect(files.get('pictures/1.png')!.equals(Buffer.from(PNG.repeat(4), 'base64'))).toBe(true);
    expect([...files.keys()].some((k) => k.startsWith('agent/') || k.startsWith('subagents/'))).toBe(false);
    // The message and its line in transcript.md.
    expect(result.body.redactions.codename).toBe(2);
    const second = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!second.ok) throw new Error(second.code);
    expect(second.body.name).not.toBe(result.body.name);
    expect(readdirSync(downloads).sort()).toEqual([result.body.name, second.body.name].sort());
  });

  it('exports a Chat session from the Chat home', async () => {
    const rt = start(false);
    const body = await scan(rt, CHAT_ID);
    const result = await save(
      rt,
      { snapshot: body.snapshot, contents: ['conversation', 'setup'], keep: [], extra: [], check: null },
      CHAT_ID,
    );
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    expect(files.get('conversation/updates.jsonl')!.toString('utf8')).toContain('hello from chat');
    expect(JSON.parse(files.get('setup.json')!.toString('utf8'))).toMatchObject({ session: { mode: 'chat' } });
  });

  it('says so when the key store fails, and still takes out a key it reads again at the save', async () => {
    const store = new FlakyStore();
    const rt = start(false, { secrets: store });
    const body = await scan(rt);
    expect(body.keys).toEqual({ complete: false });
    expect(body.findings.some((f) => f.kind === 'secret' && f.preview.startsWith(EXA_MESSAGE))).toBe(false);
    store.down = false;
    // The user keeps every row: a key the save reads again is taken out all the same.
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['conversation', 'terminal'],
      keep: body.findings.map((f) => f.id),
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    expect(result.body.keysComplete).toBe(true);
    const files = zipOf(result.body.path);
    for (const [name, data] of files) expect(data.toString('utf8'), name).not.toContain(EXA_KEY);
    expect(files.get('README.md')!.toString('utf8')).toContain('- Keys and tokens the app holds: always redacted.');
  });

  it('says so when a key store stays down, answers in part, or the endpoint read throws', async () => {
    const cases: Array<{
      secrets?: SecretStore;
      readEndpoint?: () => Promise<InferenceEndpoint | null>;
      partial?: boolean;
    }> = [
      { secrets: new FlakyStore() },
      { secrets: new FlakyStore('brave'), partial: true },
      { readEndpoint: () => Promise.reject(new Error('endpoint file unreadable')) },
    ];
    for (const keys of cases) {
      const rt = start(false, keys);
      const body = await scan(rt);
      expect(body.keys).toEqual({ complete: false });
      // The providers that answered are still taken out.
      expect(body.findings.some((f) => f.kind === 'secret' && f.preview.startsWith(EXA_MESSAGE))).toBe(
        keys.partial === true,
      );
      const result = await save(rt, {
        snapshot: body.snapshot,
        contents: ['conversation'],
        keep: [],
        extra: [],
        check: null,
      });
      if (!result.ok) throw new Error(result.code);
      expect(result.body.keysComplete).toBe(false);
      const readme = zipOf(result.body.path).get('README.md')!.toString('utf8');
      expect(readme).toContain('the app could not read all of them');
      expect(readme).not.toContain('always redacted');
      await runtime?.close();
      runtime = undefined;
      rmSync(home, { recursive: true, force: true });
      rmSync(join(base, 'traces'), { recursive: true, force: true });
      mkdirSync(home, { recursive: true });
    }
  });

  it('offers and saves a command log and a trace only a subagent has', async () => {
    const rt = start(false);
    const agentHome = join(home, '.mlx-agent');
    rmSync(join(sessionDir(agentHome, join(home, 'work', 'proj'), WORK_ID), 'terminal'), { recursive: true });
    const childCwd = join(agentHome, 'worktrees', 'proj', `subagent-${CHILD_ID}`);
    write(join(sessionDir(agentHome, childCwd, CHILD_ID), 'terminal', 'cmd-9.log'), '$ make\nchild build ok\n');
    const row = { traceId: 't2', ts: T0 + 15, model: 'qwen3.5-27b', outcome: 'ok', finishReason: 'stop' };
    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({ ...row, durationMs: 1200, promptTokens: 900, clientSession: CHILD_ID, clientCall: 'turn', clientTurn: 0 })}\n`,
    );
    const body = await scan(rt);
    const group = (id: string) => body.groups.find((g) => g.id === id)!;
    expect(group('terminal').files).toBe(1);
    expect(group('trace').files).toBe(1);
    expect(group('subagents').files).toBeGreaterThanOrEqual(3);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['subagents', 'terminal', 'trace'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    expect(files.get(`subagents/${CHILD_ID}/terminal/cmd-9.log`)!.toString('utf8')).toContain('child build ok');
    expect(files.get(`subagents/${CHILD_ID}/metrics/traces.jsonl`)!.toString('utf8')).toContain('t2');
  });

  it('puts the supervisor and the newest engine errors in setup.json, its free text scrubbed', async () => {
    const rt = start(false);
    const now = Date.now();
    write(
      join(base, 'supervisor.json'),
      JSON.stringify({
        version: 1,
        mainPid: process.pid,
        writtenAt: now,
        state: 'failed',
        pid: null,
        generation: 3,
        streak: 2,
        shortLivedFailures: 2,
        lastExit: { verdict: 'crash', code: null, signal: 'SIGABRT', atMs: now - 5_000 },
        healthStatus: null,
        nativeErrorCount: 20,
        nativeErrorsCapped: true,
        lastNativeErrorContext: `mmap ${home}/models/q/weights.safetensors failed\nkey ${EXA_KEY}`,
        lastNativeErrorAt: now - 4_000,
        failureReason: `Could not load /Volumes/ClientX/model.gguf for ${USER}: token ghp_R3alLook1ngT0kenAAAA1111bbbb2222cccc`,
      }),
    );
    const failed = { ts: T0 + 50, model: 'qwen3.5-27b', outcome: 'error', durationMs: 31.6 };
    write(
      join(base, 'traces', '2027-01-15-2.jsonl'),
      `${JSON.stringify({ ...failed, traceId: 'e1', errorKind: 'exception', failPhase: 'prefill', endpoint: 'messages', dispatch: 'start' })}\n`,
    );
    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const text = zipOf(result.body.path).get('setup.json')!.toString('utf8');
    for (const leak of [EXA_KEY, 'ghp_R3al', home, 'ClientX', USER]) expect(text).not.toContain(leak);
    const engine = (JSON.parse(text) as { engine: Record<string, any> }).engine;
    expect(engine.supervisor).toMatchObject({
      state: 'failed',
      generation: 3,
      streak: 2,
      shortLivedFailures: 2,
      lastExit: { verdict: 'crash', code: null, signal: 'SIGABRT' },
      nativeErrors: '20+',
    });
    expect(engine.supervisor.lastExit.ageMs).toBeGreaterThanOrEqual(5_000);
    expect(engine.supervisor.lastNativeError).toBe('mmap <path> failed key [redacted]');
    expect(engine.supervisor.startFailure).toContain('Could not load');
    expect(engine.recentErrors).toEqual([
      {
        at: new Date(T0 + 50).toISOString(),
        model: 'qwen3.5-27b',
        kind: 'exception',
        phase: 'prefill',
        endpoint: 'messages',
        dispatch: 'start',
        durationMs: 32,
      },
    ]);
  });

  it('model check: 409 with no model loaded, its text route never answers a page, an unknown check is 404', async () => {
    const rt = start(false);
    const body = await scan(rt);
    const path = `/api/sessions/${WORK_ID}/export/check`;
    expect(await rt.call({ method: 'POST', path, body: { snapshot: body.snapshot } })).toMatchObject({
      ok: false,
      code: 'E_CONFLICT',
      reason: 'no-model',
    });
    expect(await rt.call({ method: 'POST', path, body: { snapshot: 'x' } })).toMatchObject({
      ok: false,
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'POST', path: `${path}-text`, body: { snapshot: body.snapshot } })).toMatchObject({
      ok: false,
      code: 'E_NOT_FOUND',
    });
    expect(await rt.call({ method: 'GET', path: `${path}/${body.snapshot}` })).toMatchObject({
      ok: false,
      code: 'E_NOT_FOUND',
    });
    expect(await rt.call({ method: 'DELETE', path: `${path}/${body.snapshot}` })).toMatchObject({
      ok: true,
      body: { cancelled: false },
    });
  });

  it('leaves out what Rewind took out: the prompt, its tool call and log, its events, rewind points and subagent', async () => {
    const rt = start(false);
    const agentHome = join(home, '.mlx-agent');
    const cwd = join(home, 'work', 'proj');
    const dir = sessionDir(agentHome, cwd, WORK_ID);
    const gone = 'Zephyrine';
    const call = 'toolu_0f0e0d0c0b0a09080706050403020100';
    const rewoundChild = '01b30000-0000-7000-8000-0000000000aa';
    const iso = (at: number): string => new Date(at).toISOString();
    const xai = (at: number, update: Record<string, unknown>): string =>
      JSON.stringify({
        method: '_x.ai/session/update',
        params: { sessionId: WORK_ID, update, _meta: { agentTimestampMs: at } },
      });
    const updates = readFileSync(join(dir, 'updates.jsonl'), 'utf8');
    write(
      join(dir, 'updates.jsonl'),
      updates +
        [
          line(WORK_ID, T0 + 100_000, {
            ...chunk('user_message_chunk', `the ${gone} plan`),
            _meta: { promptIndex: 2 },
          }),
          line(WORK_ID, T0 + 110_000, {
            sessionUpdate: 'tool_call',
            toolCallId: call,
            title: 'bash',
            status: 'completed',
            rawInput: { command: `cat ${gone}.txt` },
          }),
          line(WORK_ID, T0 + 112_000, chunk('agent_message_chunk', `Started ${rewoundChild} for it.`)),
          xai(T0 + 120_000, { sessionUpdate: 'rewind_marker', target_prompt_index: 2, created_at: iso(T0 + 120_000) }),
          line(WORK_ID, T0 + 200_000, {
            ...chunk('user_message_chunk', 'after the rewind'),
            _meta: { promptIndex: 2 },
          }),
        ].join('\n') +
        '\n',
    );
    write(join(dir, 'terminal', `${call}.log`), `$ cat ${gone}.txt\n`);
    write(
      join(dir, 'events.jsonl'),
      [
        { ts: iso(T0 + 5_000), type: 'turn_started' },
        { ts: iso(T0 + 111_000), type: 'tool_completed', error: `no ${gone}` },
        { ts: iso(T0 + 210_000), type: 'turn_ended' },
      ]
        .map((e) => JSON.stringify(e))
        .join('\n') + '\n',
    );
    write(
      join(dir, 'rewind_points.jsonl'),
      [
        { prompt_index: 1, created_at: iso(T0 + 30_000), file_snapshots: {} },
        { prompt_index: 2, created_at: iso(T0 + 101_000), file_snapshots: { [`${gone}.txt`]: {} } },
      ]
        .map((e) => JSON.stringify(e))
        .join('\n') + '\n',
    );
    const childCwd = join(agentHome, 'worktrees', 'proj', `subagent-${rewoundChild}`);
    const child = sessionDir(agentHome, childCwd, rewoundChild);
    write(
      join(child, 'summary.json'),
      summary(rewoundChild, childCwd, { session_kind: 'subagent', parent_session_id: WORK_ID }),
    );
    write(
      join(child, 'updates.jsonl'),
      `${line(rewoundChild, T0 + 113_000, chunk('agent_message_chunk', `${gone} notes`))}\n`,
    );
    write(
      join(dir, 'subagents', rewoundChild, 'meta.json'),
      JSON.stringify({
        parent_session_id: WORK_ID,
        child_session_id: rewoundChild,
        subagent_type: 'explore',
        status: 'completed',
        started_at: iso(T0 + 113_000),
      }),
    );
    const body = await scan(rt);
    expect(body.subagents).toBe(1);
    expect(JSON.stringify(body.findings)).not.toContain(gone);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: EXPORT_GROUPS.filter((g) => g !== 'pictures'),
      keep: body.findings.map((f) => f.id),
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    for (const [name, data] of files) {
      expect(data.toString('utf8'), name).not.toContain(gone);
      expect(name).not.toContain(rewoundChild);
      expect(name).not.toContain(call);
    }
    expect(files.get('conversation/updates.jsonl')!.toString('utf8')).toContain('after the rewind');
    const events = files.get('agent/events.jsonl')!.toString('utf8');
    expect(events).toContain('turn_started');
    expect(events).toContain('turn_ended');
    expect(files.get('agent/rewind_points.jsonl')!.toString('utf8')).toContain('"prompt_index":1');
    expect(files.has(`subagents/${CHILD_ID}/conversation/updates.jsonl`)).toBe(true);
  });

  it('trusts only the ids of the session: a credential under an id key of a tool output is found, call ids are not', async () => {
    const rt = start(false);
    const dir = sessionDir(join(home, '.mlx-agent'), join(home, 'work', 'proj'), WORK_ID);
    const call = 'toolu_7d1f0c3b9a2e4f6081726354a5b6c7d8';
    // Not token-prefixed, so only the id rules decide.
    const leaked = 'Qx7rT2mZ9kL4vB8nW1cY6pD3sF5hJ0gA';
    const prefixed = 'sk-proj-R3alLook1ngT0kenBBBB2222cccc';
    const updates = readFileSync(join(dir, 'updates.jsonl'), 'utf8');
    write(
      join(dir, 'updates.jsonl'),
      updates +
        line(WORK_ID, T0 + 40_000, {
          sessionUpdate: 'tool_call',
          toolCallId: call,
          title: 'curl',
          status: 'completed',
          rawOutput: { request_id: leaked, id: prefixed, items: [{ id: leaked }] },
        }) +
        '\n',
    );
    write(join(dir, 'terminal', `${call}.log`), `$ curl api\n{"request_id": "${leaked}"}\nlog of ${call}\n`);
    write(
      join(dir, 'chat_history.jsonl'),
      [
        { role: 'assistant', tool_calls: [{ id: call, type: 'function' }] },
        { role: 'tool', tool_call_id: call, content: `{"id": "${leaked}"}` },
      ]
        .map((e) => JSON.stringify(e))
        .join('\n') + '\n',
    );
    write(
      join(dir, 'events.jsonl'),
      `${JSON.stringify({ type: 'tool_completed', tool_call_id: call, request_id: leaked })}\n`,
    );
    const body = await scan(rt);
    const tokens = body.findings.filter((f) => f.kind === 'token');
    // One row for each value, placed where it is first seen; the call id is in none of them.
    expect(tokens.filter((f) => f.count > 1 && f.preview.length > 0).length).toBeGreaterThanOrEqual(2);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['conversation', 'agent', 'terminal'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    const all = [...files.values()].map((d) => d.toString('utf8')).join('\n');
    expect(all).not.toContain(leaked);
    expect(all).not.toContain(prefixed);
    expect(all).toContain(call);
    expect(files.has(`terminal/${call}.log`)).toBe(true);
  });

  it('never exempts a session id seen where a credential sits', async () => {
    const rt = start(false);
    const dir = sessionDir(join(home, '.mlx-agent'), join(home, 'work', 'proj'), WORK_ID);
    const call = 'toolu_a1b2c3d4e5f60718293a4b5c6d7e8f90';
    const updates = readFileSync(join(dir, 'updates.jsonl'), 'utf8');
    write(
      join(dir, 'updates.jsonl'),
      updates +
        line(WORK_ID, T0 + 40_000, { sessionUpdate: 'tool_call', toolCallId: call, title: 'x', status: 'completed' }) +
        '\n',
    );
    write(join(dir, 'terminal', 'cmd-1.log'), `curl -H "Authorization: Bearer ${call}" api\n`);
    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['conversation', 'terminal'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const all = [...zipOf(result.body.path).values()].map((d) => d.toString('utf8')).join('\n');
    expect(all).not.toContain(call);
  });

  it('validates bodies strictly and answers 404, 409 and 400 in their places', async () => {
    const rt = start(false);
    const body = await scan(rt);
    const ok = { snapshot: body.snapshot, contents: ['conversation'], keep: [], extra: [], check: null };
    expect(
      await rt.call({ method: 'POST', path: `/api/sessions/${WORK_ID}/export/scan`, body: { host: {} } }),
    ).toMatchObject({
      ok: false,
      code: 'E_BAD_REQUEST',
    });
    for (const bad of [
      null,
      { ...ok, extra: undefined },
      { ...ok, more: 1 },
      { ...ok, snapshot: 'x' },
      { ...ok, contents: [] },
      { ...ok, contents: ['conversation', 'conversation'] },
      { ...ok, contents: ['everything'] },
      { ...ok, keep: ['x1'] },
      { ...ok, extra: [{ text: 'a', kind: 'name' }] },
      { ...ok, extra: [{ text: 'Ann', kind: 'secret' }] },
      { ...ok, extra: [{ text: 'Ann', kind: 'name', where: 'm1' }] },
      { ...ok, check: undefined },
      { ...ok, check: { model: 'm', share: 2 } },
      { ...ok, check: { model: '', share: 0.5 } },
      { ...ok, check: { model: 'm', share: 0.5, rows: 1 } },
    ]) {
      expect(await save(rt, bad), JSON.stringify(bad)).toMatchObject({ ok: false, code: 'E_BAD_REQUEST' });
    }
    expect(readExportSaveBody(ok)).toEqual(ok);
    const missing = await rt.call({
      method: 'POST',
      path: '/api/sessions/01b30000-0000-7000-8000-0000000000ff/export/scan',
    });
    expect(missing).toMatchObject({ ok: false, code: 'E_NOT_FOUND' });
    const stale = await save(rt, { ...ok, snapshot: '00000000-0000-4000-8000-000000000000' });
    expect(stale).toMatchObject({ ok: false, code: 'E_CONFLICT', reason: 'export-expired' });
    const other = await save(rt, ok, CHAT_ID);
    expect(other).toMatchObject({ ok: false, code: 'E_CONFLICT' });
    expect(existsSync(downloads)).toBe(false);
  });

  it('reveal: 503 outside the app, a strict body, and the path handed to MAIN in the app', async () => {
    const path = join(downloads, exportName(WORK_ID, T0));
    const outside = start(false);
    expect(await outside.call({ method: 'POST', path: '/api/app/reveal', body: { path } })).toMatchObject({
      ok: false,
      code: 'E_UNAVAILABLE',
      reason: 'no-reveal',
    });
    for (const bad of [
      { path: 'portato-debug-x.zip' },
      { path: '/tmp/other.zip' },
      { path, x: 1 },
      { path: `${path}\u0000` },
    ]) {
      expect(readRevealBody(bad)).toBeNull();
    }
    const req = (body: unknown): ApiRequest => ({
      method: 'POST',
      path: '/api/app/reveal',
      query: new URLSearchParams(),
      params: {},
      body,
    });
    const seen: string[] = [];
    expect(handleReveal({ revealControl: (p) => seen.push(p) }, req({ path }))).toEqual({ requested: true });
    expect(seen).toEqual([path]);
    expect(() => handleReveal({ revealControl: (p) => seen.push(p) }, req({ path: '/etc/passwd' }))).toThrow();
  });
});

describe('export zip writer', () => {
  it('writes an archive unzip accepts, UTF-8 names, contents round trip, stored when deflate does not help', () => {
    const dir = join(base, 'zip');
    mkdirSync(dir, { recursive: true });
    const entries = [
      { name: 'a.txt', data: Buffer.from('hello '.repeat(1000)) },
      { name: 'ü/名前.json', data: Buffer.from('{"x":1}') },
      { name: 'empty.txt', data: Buffer.alloc(0) },
      { name: 'rand.bin', data: Buffer.from(Array.from({ length: 256 }, (_, i) => (i * 97) % 256)) },
    ];
    const zip = writeZip(entries, T0);
    const path = join(dir, 'x.zip');
    writeFileSync(path, zip);
    expect(execFileSync('unzip', ['-t', path]).toString()).toContain('No errors detected');
    const back = readZip(zip);
    for (const e of entries) expect(back.get(e.name)!.equals(e.data)).toBe(true);
    expect(execFileSync('unzip', ['-p', path, 'a.txt']).toString()).toBe('hello '.repeat(1000));
  });

  it('refuses past the cap', () => {
    expect(() => writeZip([{ name: 'big', data: randomBytes(4096) }], T0, 1024)).toThrow(ZipTooLargeError);
  });
});

describe('saving the zip file', () => {
  const nameOf = (n: number): string => exportName(WORK_ID, T0, n);

  it('a write that fails half way leaves no zip and no temp file', () => {
    const dir = join(base, 'save');
    const data = Buffer.alloc(64 * 1024, 7);
    expect(() =>
      saveFile(dir, data, nameOf, (path, bytes) => {
        writeFileSync(path, bytes.subarray(0, bytes.length / 2), { flag: 'wx' });
        throw Object.assign(new Error('disk full'), { code: 'ENOSPC' });
      }),
    ).toThrow('disk full');
    expect(readdirSync(dir)).toEqual([]);
  });

  it('never replaces a file of the same name, and leaves only the zip', () => {
    const dir = join(base, 'save');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, nameOf(1)), 'older export');
    const saved = saveFile(dir, Buffer.from('new zip'), nameOf);
    expect(saved.name).toBe(nameOf(2));
    expect(readFileSync(join(dir, nameOf(1)), 'utf8')).toBe('older export');
    expect(readFileSync(saved.path, 'utf8')).toBe('new zip');
    expect(readdirSync(dir).sort()).toEqual([nameOf(1), nameOf(2)].sort());
  });
});
