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
import { writeBrowserShot } from '../src/chat/browser-shots.js';
import type { BrowserControl } from '../src/chat/browser/main-wire.js';
import { formatShotText } from '../src/chat/browser/result-text.js';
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
  keys: {
    secrets?: SecretStore;
    readEndpoint?: () => Promise<InferenceEndpoint | null>;
    browserControl?: BrowserControl;
  } = {},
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
    ...(keys.browserControl !== undefined ? { browserControl: keys.browserControl } : {}),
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
      browser?: { available: boolean };
    };
    expect(setup.portato).toBe('0.0.29');
    expect(setup.session.mode).toBe('work');
    expect(setup.browser).toEqual({ available: false });
  });

  it('records browser availability in setup.json when browserControl is wired', async () => {
    const rt = start(false, {
      browserControl: {
        call: async () => null,
        abort: () => {},
        onEvent: () => () => {},
      },
    });
    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setup = JSON.parse(zipOf(result.body.path).get('setup.json')!.toString('utf8')) as {
      browser?: { available: boolean };
    };
    expect(setup.browser).toEqual({ available: true });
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

  it('exports residency trace counters, live process snapshot (without turns/port), and session-scoped historical runtime records', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const otherPid = process.pid + 50000;
    const now = Date.now();
    const procStartedAt = T0 - 5000;
    const otherSessionId = '01b30000-0000-7000-8000-000000009999';
    const otherTraceId = 'trace-OTHER-SESSION-SECRET-ID';
    const secretStateNamespace = 'ns-secret-dir-name';

    // Replace traces with a PID-attributed MoE trace carrying residency & SSD-streaming counters + coldRoot.
    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      [
        JSON.stringify({
          v: 2,
          traceId: 't-moe-1',
          ts: T0 + 15,
          pid: livePid,
          model: 'Qwen4-35B-A3B',
          modelType: 'qwen4_exp',
          outcome: 'ok',
          endpoint: 'messages',
          stream: true,
          dispatch: 'start',
          finishReason: 'stop',
          durationMs: 3200,
          promptTokens: 1800,
          outputTokens: 120,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 0,
          coldRoot: join(home, '.cache', 'cold-secret'),
          expertResidency: 'host-gate',
          expertSlots: 112,
          slotHits: 4096,
          slotMisses: 128,
          fillMicros: 45200,
          prefillFillMicros: 91300,
          routeReplays: 14,
          hostTailLayers: 4,
          statePublicationsRefused: 2,
          mtpProposed: 60,
          reasoningClose: 'model',
          outputCap: 8192,
        }),
      ].join('\n') + '\n',
    );

    // Seed historical runtime JSONL for BOTH the session's PID and an unrelated PID (must be excluded).
    write(
      join(base, 'runtime', `2027-01-15-${livePid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: T0 - 4000,
          pid: livePid,
          startedAt: procStartedAt,
          host: 'desktop',
          version: '0.0.30',
          port: 54321,
          chip: 'Apple M5 Max',
          wiredLimitBytes: 100_000_000_000,
          totalMemBytes: 128_000_000_000,
        }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 3000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Qwen4-35B-A3B',
          modelType: 'qwen4_exp',
          capability: 'chat',
          ms: 6123.5,
          ok: true,
          residency: 'host-gate',
          expertSlots: 112,
          expertCount: 256,
          bankBudgetBytes: 15_000_000_000,
          liveNonReclaimableBytes: 20_000_000_000,
          hostWiredBytes: 10_000_000_000,
          hostCompressorBytes: 2_500_000_000,
          hostAnonymousBytes: 8_500_000_000,
          hostPurgeableBytes: 1_000_000_000,
          anonymousNeedBytes: 7_000_000_000,
          selfMlxBytes: 3_500_000_000,
          warmupMs: 1400.5,
          warmupSteps: 5,
          warmupSkipped: 0,
          warmupReset: 0,
          warmupPipelines: 36,
          warmupCompileMs: 1100.25,
          warmupPeakBytes: 25_000_000_000,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 100,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Qwen4-35B-A3B',
          turns: 1,
          blockCapacity: 2048,
          allocatedBlocks: 100,
          freeBlocks: 1948,
          reclaimableBlocks: 0,
          watermarkBlocks: 32,
          reservedBlocks: 0,
          memoryCapacityBytes: 16_000_000_000,
          memoryWatermarkBytes: 512_000_000,
          reservedBlockBytes: 0,
          reservedStateBytes: 0,
          globalSteps: 100,
          admitted: 1,
          completed: 1,
          maxBatchOccupancy: 1,
          fusedGreedyEpilogueSteps: 0,
          admissionDeferredBlocks: 0,
          admissionDeferredState: 0,
          rowsAllocEvicted: 0,
          preemptions: 1,
          preemptionsRecompute: 1,
          preemptionsSsd: 0,
          ssdRestoreWaiting: 0,
          ssdRestoreBytes: 0,
          ssdRestoreWaitMs: 0,
          occHist: [[1, 100]],
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Qwen4-35B-A3B',
          turns: 4,
          blockCapacity: 2048,
          allocatedBlocks: 256,
          freeBlocks: 1792,
          reclaimableBlocks: 64,
          watermarkBlocks: 32,
          reservedBlocks: 16,
          memoryCapacityBytes: 16_000_000_000,
          memoryWatermarkBytes: 512_000_000,
          reservedBlockBytes: 128_000_000,
          reservedStateBytes: 4_000_000,
          globalSteps: 640,
          admitted: 4,
          completed: 4,
          maxBatchOccupancy: 2,
          fusedGreedyEpilogueSteps: 12,
          admissionDeferredBlocks: 1,
          admissionDeferredState: 0,
          rowsAllocEvicted: 2,
          preemptions: 3,
          preemptionsRecompute: 1,
          preemptionsSsd: 2,
          ssdRestoreWaiting: 0,
          ssdRestoreBytes: 8192,
          ssdRestoreWaitMs: 14.5,
          occHist: [
            [1, 500],
            [2, 140],
          ],
        }),
      ].join('\n') + '\n',
    );
    write(
      join(base, 'runtime', `2027-01-15-${otherPid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: T0 - 4000,
          pid: otherPid,
          startedAt: procStartedAt,
          host: 'serve',
          version: '0.0.30',
          port: 59999,
          chip: 'Apple M5 Max',
          wiredLimitBytes: 50_000_000_000,
          totalMemBytes: 64_000_000_000,
        }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 3000,
          pid: otherPid,
          startedAt: procStartedAt,
          model: 'Unrelated-Other-Model',
          modelType: 'qwen3_5',
          capability: 'chat',
          ms: 999,
          ok: true,
        }),
      ].join('\n') + '\n',
    );

    // Seed a live heartbeat with mem/wiredLimit, governor, models[].experts + pool, plus turns/port/stateCache that must stay out.
    write(
      join(base, 'runtime', `live-${livePid}.json`),
      JSON.stringify({
        v: 3,
        pid: livePid,
        startedAt: procStartedAt,
        ts: now,
        intervalMs: 1000,
        host: 'desktop',
        version: '0.0.30',
        port: 54321,
        formFactor: 'laptop',
        persistPagedCache: true,
        coldCapture: { blocks: 32, ms: 250 },
        stateCache: { dir: join(home, '.cache', 'state-secret'), limitBytes: 10_000_000_000 },
        health: 'ok',
        mem: {
          active: 22_000_000_000,
          peak: 26_000_000_000,
          cache: 3_000_000_000,
          wiredLimit: 100_000_000_000,
          rss: 28_000_000_000,
        },
        governor: {
          pressure: 'warning',
          hostPressure: 'normal',
          growthAllowed: true,
          hostSpareBytes: 12_000_000_000,
          hostSpareReserveBytes: 4_000_000_000,
          hostHeadroomBytes: 8_000_000_000,
          publicationsRefused: 2,
          diskStatePublications: 5,
          deniedReservations: 1,
          metalOutOfMemory: 0,
        },
        work: { ms: { loading: 6000, waiting: 10, prepare: 200, prefill: 1500, decode: 4000, running: 0 } },
        rates: { windowMs: 10_000, outputTps: 42.5, prefillTps: 810.2 },
        loading: [],
        counters: { ok: 4, error: 0, cancelled: 0, outputTokens: 512, loads: 1, rejected: 0 },
        models: [
          {
            name: 'Qwen4-35B-A3B',
            modelType: 'qwen4_exp',
            ctxWindow: 131072,
            paged: true,
            maxConcurrent: 4,
            loadedAt: T0 - 3000,
            loadMs: 6123.5,
            inFlight: 1,
            queued: 0,
            queueLimit: 16,
            pool: {
              at: now - 500,
              blockCapacity: 2048,
              allocatedBlocks: 256,
              freeBlocks: 1792,
              reclaimableBlocks: 64,
            },
            stateNamespace: secretStateNamespace,
            experts: { inMemory: 112, total: 256, streaming: true },
            images: false,
          },
        ],
        turns: [
          {
            traceId: otherTraceId,
            model: 'Qwen4-35B-A3B',
            modelId: 'Qwen4-35B-A3B',
            ctxWindow: 131072,
            startedAt: now - 1000,
            stream: true,
            dispatch: 'start',
            phase: 'decode',
            waitMs: 1,
            slotMs: 0,
            slotReason: null,
            prepareMs: 20,
            prefillElapsedMs: 300,
            decodeElapsedMs: 700,
            promptTokens: 500,
            cachedTokens: 0,
            prefillTotal: 500,
            prefillDone: 500,
            generatedTokens: 30,
            clientSession: otherSessionId,
          },
        ],
      }),
    );

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['trace', 'setup'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);

    // 1. Verify traces.jsonl has unpacked residency counters & expert metadata, without cold_root or residency_deltas.
    const traceRaw = files.get('metrics/traces.jsonl')!.toString('utf8');
    expect(traceRaw).not.toContain('cold_root');
    expect(traceRaw).not.toContain('residency_deltas');
    const traceRow = JSON.parse(traceRaw.trimEnd()) as Record<string, unknown>;
    expect(traceRow).toMatchObject({
      trace_id: 't-moe-1',
      expert_residency: 'host-gate',
      expert_slots: 112,
      slotHits: 4096,
      slotMisses: 128,
      fillMicros: 45200,
      prefillFillMicros: 91300,
      routeReplays: 14,
      hostTailLayers: 4,
      statePublicationsRefused: 2,
      mtpProposed: 60,
      reasoningClose: 'model',
      outputCap: 8192,
    });

    // 2. Verify setup.json has live processes (without turns/port/stateCache/stateNamespace) and session-scoped runtime.
    const setupText = files.get('setup.json')!.toString('utf8');
    for (const forbidden of [
      otherTraceId,
      otherSessionId,
      secretStateNamespace,
      'state-secret',
      '54321',
      '59999',
      'Unrelated-Other-Model',
      'source_file',
    ]) {
      expect(setupText).not.toContain(forbidden);
    }
    const setup = JSON.parse(setupText) as { engine: Record<string, any> };
    expect(setup.engine.status).toBe('running');
    expect(setup.engine.processes).toHaveLength(1);
    const proc = setup.engine.processes[0];
    expect(proc).toMatchObject({
      status: 'running',
      pid: livePid,
      startedAt: procStartedAt,
      host: 'desktop',
      version: '0.0.30',
      formFactor: 'laptop',
      persistPagedCache: true,
      coldCapture: { blocks: 32, ms: 250 },
      health: 'ok',
      mem: {
        active: 22_000_000_000,
        peak: 26_000_000_000,
        cache: 3_000_000_000,
        wiredLimit: 100_000_000_000,
        rss: 28_000_000_000,
      },
      governor: {
        pressure: 'warning',
        hostPressure: 'normal',
        growthAllowed: true,
        hostSpareBytes: 12_000_000_000,
        publicationsRefused: 2,
        diskStatePublications: 5,
      },
      rates: { windowMs: 10_000, outputTps: 42.5, prefillTps: 810.2 },
      counters: { ok: 4, error: 0, cancelled: 0, outputTokens: 512, loads: 1, rejected: 0 },
    });
    expect(proc).not.toHaveProperty('turns');
    expect(proc).not.toHaveProperty('port');
    expect(proc).not.toHaveProperty('stateCache');
    expect(proc.models).toHaveLength(1);
    expect(proc.models[0]).toMatchObject({
      name: 'Qwen4-35B-A3B',
      modelType: 'qwen4_exp',
      ctxWindow: 131072,
      paged: true,
      experts: { inMemory: 112, total: 256, streaming: true },
      pool: { blockCapacity: 2048, allocatedBlocks: 256, freeBlocks: 1792, reclaimableBlocks: 64 },
      images: false,
    });
    expect(proc.models[0]).not.toHaveProperty('stateNamespace');

    const rtData = setup.engine.runtime;
    expect(rtData.procs).toEqual([
      {
        procKey: `${procStartedAt}-${livePid}`,
        pid: livePid,
        startedAt: procStartedAt,
        host: 'desktop',
        version: '0.0.30',
        chip: 'Apple M5 Max',
        wiredLimitBytes: 100_000_000_000,
        totalMemBytes: 128_000_000_000,
        firstTs: T0 - 4000,
        lastTs: T0 + 500,
        exitTs: null,
      },
    ]);
    expect(rtData.procs[0]).not.toHaveProperty('port');
    expect(rtData.loads).toEqual([
      {
        procKey: `${procStartedAt}-${livePid}`,
        ts: T0 - 3000,
        model: 'Qwen4-35B-A3B',
        modelType: 'qwen4_exp',
        capability: 'chat',
        ms: 6123.5,
        ok: true,
        residency: 'host-gate',
        expertSlots: 112,
        expertCount: 256,
        bankBudgetBytes: 15_000_000_000,
        liveNonReclaimableBytes: 20_000_000_000,
        hostWiredBytes: 10_000_000_000,
        hostCompressorBytes: 2_500_000_000,
        hostAnonymousBytes: 8_500_000_000,
        hostPurgeableBytes: 1_000_000_000,
        anonymousNeedBytes: 7_000_000_000,
        selfMlxBytes: 3_500_000_000,
        warmupMs: 1400.5,
        warmupSteps: 5,
        warmupSkipped: 0,
        warmupReset: 0,
        warmupPipelines: 36,
        warmupCompileMs: 1100.25,
        warmupPeakBytes: 25_000_000_000,
      },
    ]);
    // Only the latest sched snapshot per (proc_key, model) is exported, with parsed occHist.
    expect(rtData.sched).toHaveLength(1);
    expect(rtData.sched[0]).toMatchObject({
      procKey: `${procStartedAt}-${livePid}`,
      ts: T0 + 500,
      model: 'Qwen4-35B-A3B',
      blockCapacity: 2048,
      memoryCapacityBytes: 16_000_000_000,
      preemptions: 3,
      preemptionsSsd: 2,
      turns: 4,
      occHist: [
        [1, 500],
        [2, 140],
      ],
    });
    expect(rtData.sched[0]).not.toHaveProperty('source_file');

    // 3. Chat session has no traces: verify bounded fallback still populates recent runtime records.
    const chatScan = await scan(rt, CHAT_ID);
    const chatSave = await save(
      rt,
      { snapshot: chatScan.snapshot, contents: ['setup'], keep: [], extra: [], check: null },
      CHAT_ID,
    );
    if (!chatSave.ok) throw new Error(chatSave.code);
    const chatSetup = JSON.parse(zipOf(chatSave.body.path).get('setup.json')!.toString('utf8')) as {
      engine: { runtime: { procs: Array<{ pid: number }>; loads: unknown[]; sched: unknown[] } };
    };
    expect(chatSetup.engine.runtime.procs.length).toBe(2);
    expect(chatSetup.engine.runtime.loads.length).toBe(2);
    expect(chatSetup.engine.runtime.sched.length).toBe(1);
  });

  it('scopes runtime_sched and runtime_loads on a reused process to the session models and time span', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const procStartedAt = T0 - 30_000;
    const otherSessionId = '01b30000-0000-7000-8000-000000009999';

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      [
        JSON.stringify({
          v: 2,
          traceId: 't-sess-a-1',
          ts: T0 + 15,
          pid: livePid,
          model: 'Model-1',
          outcome: 'ok',
          durationMs: 15,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 0,
        }),
        JSON.stringify({
          v: 2,
          traceId: 't-sess-b-1',
          ts: T0 + 120_000,
          pid: livePid,
          model: 'Model-1',
          outcome: 'ok',
          durationMs: 200,
          clientSession: otherSessionId,
          clientCall: 'turn',
          clientTurn: 0,
        }),
      ].join('\n') + '\n',
    );

    write(
      join(base, 'runtime', `2027-01-15-${livePid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: procStartedAt,
          pid: livePid,
          startedAt: procStartedAt,
          host: 'desktop',
          version: '0.0.30',
        }),
        // Earlier unrelated Model 0 on the same process.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 20_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-0',
          modelType: 'qwen3_5',
          capability: 'chat',
          ms: 500,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 - 10_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-0',
          turns: 2,
          blockCapacity: 1024,
        }),
        // Session A's model load and post-turn sched settle snapshot.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 3_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-1',
          modelType: 'qwen4_exp',
          capability: 'chat',
          ms: 1200,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-1',
          turns: 1,
          preemptions: 1,
          blockCapacity: 2048,
        }),
        // Later Session B: Model 2 load + sched, plus a much later Model 1 sched.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 15_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-2',
          modelType: 'qwen3_5',
          capability: 'chat',
          ms: 800,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 15_500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-2',
          turns: 3,
          blockCapacity: 1024,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 120_500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-1',
          turns: 9,
          preemptions: 7,
          blockCapacity: 2048,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setupText = zipOf(result.body.path).get('setup.json')!.toString('utf8');
    expect(setupText).not.toContain('Model-0');
    expect(setupText).not.toContain('Model-2');
    const setup = JSON.parse(setupText) as {
      engine: {
        runtime: {
          procs: Array<{ procKey: string }>;
          loads: Array<{ procKey: string; ts: number; model: string }>;
          sched: Array<{ procKey: string; ts: number; model: string; turns: number; preemptions: number | null }>;
        };
      };
    };
    const procKey = `${procStartedAt}-${livePid}`;
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).toEqual([procKey]);
    expect(setup.engine.runtime.loads.map((l) => ({ procKey: l.procKey, ts: l.ts, model: l.model }))).toEqual([
      { procKey, ts: T0 - 3_000, model: 'Model-1' },
    ]);
    expect(setup.engine.runtime.sched).toHaveLength(1);
    expect(setup.engine.runtime.sched[0]).toMatchObject({
      procKey,
      ts: T0 + 500,
      model: 'Model-1',
      turns: 1,
      preemptions: 1,
    });
  });

  it('bounds runtime_loads and runtime_sched per PID on a multi-PID session', async () => {
    const rt = start(false);
    const pid1 = process.pid + 10_000;
    const pid2 = process.pid + 20_000;
    const started1 = T0 - 5_000;
    const started2 = T0 + 490_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      [
        JSON.stringify({
          v: 2,
          traceId: 't-pid1',
          ts: T0 + 1_000,
          pid: pid1,
          model: 'Model-A',
          outcome: 'ok',
          durationMs: 400,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 0,
        }),
        JSON.stringify({
          v: 2,
          traceId: 't-pid2',
          ts: T0 + 500_000,
          pid: pid2,
          model: 'Model-B',
          outcome: 'ok',
          durationMs: 600,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 1,
        }),
      ].join('\n') + '\n',
    );

    write(
      join(base, 'runtime', `2027-01-15-${pid1}.jsonl`),
      [
        JSON.stringify({ v: 1, k: 'proc', ts: started1, pid: pid1, startedAt: started1, host: 'desktop' }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 2_000,
          pid: pid1,
          startedAt: started1,
          model: 'Model-A',
          capability: 'chat',
          ms: 900,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 1_500,
          pid: pid1,
          startedAt: started1,
          model: 'Model-A',
          turns: 2,
          blockCapacity: 2048,
        }),
        // Post-PID1 activity that still precedes PID2's maxTs (T0 + 500_000): must be excluded by PID1's own bound.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 50_000,
          pid: pid1,
          startedAt: started1,
          model: 'PID1-Later-Model',
          capability: 'chat',
          ms: 700,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 50_500,
          pid: pid1,
          startedAt: started1,
          model: 'PID1-Later-Model',
          turns: 4,
          blockCapacity: 1024,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 100_000,
          pid: pid1,
          startedAt: started1,
          model: 'Model-A',
          turns: 99,
          blockCapacity: 2048,
        }),
      ].join('\n') + '\n',
    );

    write(
      join(base, 'runtime', `2027-01-15-${pid2}.jsonl`),
      [
        JSON.stringify({ v: 1, k: 'proc', ts: started2, pid: pid2, startedAt: started2, host: 'desktop' }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 495_000,
          pid: pid2,
          startedAt: started2,
          model: 'Model-B',
          capability: 'chat',
          ms: 1100,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 500_500,
          pid: pid2,
          startedAt: started2,
          model: 'Model-B',
          turns: 5,
          blockCapacity: 4096,
        }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 520_000,
          pid: pid2,
          startedAt: started2,
          model: 'PID2-Later-Model',
          capability: 'chat',
          ms: 600,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 530_000,
          pid: pid2,
          startedAt: started2,
          model: 'Model-B',
          turns: 42,
          blockCapacity: 4096,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setupText = zipOf(result.body.path).get('setup.json')!.toString('utf8');
    expect(setupText).not.toContain('PID1-Later-Model');
    expect(setupText).not.toContain('PID2-Later-Model');
    const setup = JSON.parse(setupText) as {
      engine: {
        runtime: {
          procs: Array<{ procKey: string; pid: number }>;
          loads: Array<{ procKey: string; ts: number; model: string }>;
          sched: Array<{ procKey: string; ts: number; model: string; turns: number }>;
        };
      };
    };
    const key1 = `${started1}-${pid1}`;
    const key2 = `${started2}-${pid2}`;
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).toEqual([key2, key1]);
    expect(setup.engine.runtime.loads.map((l) => ({ procKey: l.procKey, ts: l.ts, model: l.model }))).toEqual([
      { procKey: key1, ts: T0 - 2_000, model: 'Model-A' },
      { procKey: key2, ts: T0 + 495_000, model: 'Model-B' },
    ]);
    expect(
      setup.engine.runtime.sched.map((s) => ({ procKey: s.procKey, ts: s.ts, model: s.model, turns: s.turns })),
    ).toEqual([
      { procKey: key2, ts: T0 + 500_500, model: 'Model-B', turns: 5 },
      { procKey: key1, ts: T0 + 1_500, model: 'Model-A', turns: 2 },
    ]);
  });

  it('matches long-running turns via duration_ms and filters unknown-model sched rows before ranking', async () => {
    const rt = start(false);
    const longPid = process.pid + 30_000;
    const unknownPid = process.pid + 40_000;
    const longStarted = T0 - 10_000;
    const unknownStarted = T0 - 5_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      [
        // Turn ran 180s (T0..T0+180_000) while process exited at T0+10_000 (>60s before trace.ts).
        JSON.stringify({
          v: 2,
          traceId: 't-long-1',
          ts: T0 + 180_000,
          pid: longPid,
          model: 'Long-Model',
          outcome: 'ok',
          durationMs: 180_000,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 0,
        }),
        // Trace with no model / modelId -> model_key = 'unknown'.
        JSON.stringify({
          v: 2,
          traceId: 't-unknown-1',
          ts: T0 + 1_000,
          pid: unknownPid,
          outcome: 'ok',
          durationMs: 500,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 1,
        }),
      ].join('\n') + '\n',
    );

    write(
      join(base, 'runtime', `2027-01-15-${longPid}.jsonl`),
      [
        JSON.stringify({ v: 1, k: 'proc', ts: longStarted, pid: longPid, startedAt: longStarted, host: 'desktop' }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 5_000,
          pid: longPid,
          startedAt: longStarted,
          model: 'Long-Model',
          capability: 'chat',
          ms: 500,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 5_000,
          pid: longPid,
          startedAt: longStarted,
          model: 'Long-Model',
          turns: 1,
          blockCapacity: 2048,
        }),
        JSON.stringify({ v: 1, k: 'exit', ts: T0 + 10_000, pid: longPid, startedAt: longStarted }),
      ].join('\n') + '\n',
    );

    write(
      join(base, 'runtime', `2027-01-15-${unknownPid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: unknownStarted,
          pid: unknownPid,
          startedAt: unknownStarted,
          host: 'desktop',
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 1_500,
          pid: unknownPid,
          startedAt: unknownStarted,
          model: 'Fallback-Model',
          turns: 3,
          blockCapacity: 1024,
        }),
        // Later future sched for the same model: must NOT shadow the in-window row during ROW_NUMBER().
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 120_000,
          pid: unknownPid,
          startedAt: unknownStarted,
          model: 'Fallback-Model',
          turns: 77,
          blockCapacity: 1024,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setup = JSON.parse(zipOf(result.body.path).get('setup.json')!.toString('utf8')) as {
      engine: {
        runtime: {
          procs: Array<{ procKey: string }>;
          loads: Array<{ procKey: string; model: string }>;
          sched: Array<{ procKey: string; ts: number; model: string; turns: number }>;
        };
      };
    };
    const longKey = `${longStarted}-${longPid}`;
    const unknownKey = `${unknownStarted}-${unknownPid}`;
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).toEqual([unknownKey, longKey]);
    expect(setup.engine.runtime.loads.map((l) => ({ procKey: l.procKey, model: l.model }))).toEqual([
      { procKey: longKey, model: 'Long-Model' },
    ]);
    expect(
      setup.engine.runtime.sched.map((s) => ({ procKey: s.procKey, ts: s.ts, model: s.model, turns: s.turns })),
    ).toEqual([
      { procKey: longKey, ts: T0 + 5_000, model: 'Long-Model', turns: 1 },
      { procKey: unknownKey, ts: T0 + 1_500, model: 'Fallback-Model', turns: 3 },
    ]);
  });

  it('resolves recycled PIDs per trace without leaking a newer process instance', async () => {
    const rt = start(false);
    const recycledPid = 42;
    const startedA = T0 - 10_000;
    const exitedA = T0 + 1_000;
    const startedB = T0 + 5_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 't-recycled-a',
        ts: T0 + 15,
        pid: recycledPid,
        model: 'Model-1',
        outcome: 'ok',
        durationMs: 15,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    write(
      join(base, 'runtime', `2027-01-15-${recycledPid}.jsonl`),
      [
        // Process A served Session A and exited at T0 + 1_000.
        JSON.stringify({ v: 1, k: 'proc', ts: startedA, pid: recycledPid, startedAt: startedA, host: 'desktop' }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 3_000,
          pid: recycledPid,
          startedAt: startedA,
          model: 'Model-1',
          capability: 'chat',
          ms: 900,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 500,
          pid: recycledPid,
          startedAt: startedA,
          model: 'Model-1',
          turns: 1,
          blockCapacity: 2048,
        }),
        JSON.stringify({ v: 1, k: 'exit', ts: exitedA, pid: recycledPid, startedAt: startedA }),
        // Process B reused PID 42 5s later (well within 60s of T0 + 15): must be excluded completely.
        JSON.stringify({ v: 1, k: 'proc', ts: startedB, pid: recycledPid, startedAt: startedB, host: 'desktop' }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 5_500,
          pid: recycledPid,
          startedAt: startedB,
          model: 'Model-1',
          capability: 'chat',
          ms: 1100,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 6_000,
          pid: recycledPid,
          startedAt: startedB,
          model: 'Model-1',
          turns: 9,
          blockCapacity: 4096,
        }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 6_500,
          pid: recycledPid,
          startedAt: startedB,
          model: 'Model-2',
          capability: 'chat',
          ms: 700,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 7_000,
          pid: recycledPid,
          startedAt: startedB,
          model: 'Model-2',
          turns: 3,
          blockCapacity: 1024,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setupText = zipOf(result.body.path).get('setup.json')!.toString('utf8');
    const keyA = `${startedA}-${recycledPid}`;
    const keyB = `${startedB}-${recycledPid}`;
    expect(setupText).not.toContain('Model-2');
    expect(setupText).not.toContain(keyB);
    const setup = JSON.parse(setupText) as {
      engine: {
        runtime: {
          procs: Array<{ procKey: string }>;
          loads: Array<{ procKey: string; ts: number; model: string }>;
          sched: Array<{ procKey: string; ts: number; model: string; turns: number }>;
        };
      };
    };
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).toEqual([keyA]);
    expect(setup.engine.runtime.loads.map((l) => ({ procKey: l.procKey, ts: l.ts, model: l.model }))).toEqual([
      { procKey: keyA, ts: T0 - 3_000, model: 'Model-1' },
    ]);
    expect(
      setup.engine.runtime.sched.map((s) => ({ procKey: s.procKey, ts: s.ts, model: s.model, turns: s.turns })),
    ).toEqual([{ procKey: keyA, ts: T0 + 500, model: 'Model-1', turns: 1 }]);
  });

  it('excludes unrelated and superseded runtime_loads while keeping the active preceding load and in-window reloads', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const procStartedAt = T0 - 60_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 't-load-window',
        ts: T0 + 20,
        pid: livePid,
        model: 'Model-1',
        outcome: 'ok',
        durationMs: 20,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    write(
      join(base, 'runtime', `2027-01-15-${livePid}.jsonl`),
      [
        JSON.stringify({ v: 1, k: 'proc', ts: procStartedAt, pid: livePid, startedAt: procStartedAt, host: 'desktop' }),
        // Earlier unrelated model on the same long-lived process: must be excluded.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 50_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Unrelated-Model',
          capability: 'chat',
          ms: 500,
          ok: true,
        }),
        // Earlier load of Model-1 superseded before Session A started: must be excluded.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 20_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-1',
          capability: 'chat',
          ms: 1000,
          ok: true,
        }),
        // Active preceding load of Model-1 when Session A began: must be kept.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 5_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-1',
          capability: 'chat',
          ms: 1100,
          ok: true,
        }),
        // In-window reload during Session A (minStartTs = T0, maxTs = T0 + 20): must be kept.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 10,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-1',
          capability: 'chat',
          ms: 1200,
          ok: true,
        }),
        // Post-session reload of Model-1: must be excluded.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 5_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-1',
          capability: 'chat',
          ms: 1300,
          ok: true,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setupText = zipOf(result.body.path).get('setup.json')!.toString('utf8');
    expect(setupText).not.toContain('Unrelated-Model');
    const setup = JSON.parse(setupText) as {
      engine: {
        runtime: {
          procs: Array<{ procKey: string }>;
          loads: Array<{ procKey: string; ts: number; model: string }>;
        };
      };
    };
    const procKey = `${procStartedAt}-${livePid}`;
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).toEqual([procKey]);
    expect(setup.engine.runtime.loads.map((l) => ({ procKey: l.procKey, ts: l.ts, model: l.model }))).toEqual([
      { procKey, ts: T0 - 5_000, model: 'Model-1' },
      { procKey, ts: T0 + 10, model: 'Model-1' },
    ]);
  });

  it('does not attribute a crashed earlier process without an exit record when a PID is reused', async () => {
    const rt = start(false);
    const recycledPid = 77;
    const startedA = T0 - 600_000;
    const lastTsA = T0 - 300_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 't-crash-pid-reuse',
        ts: T0 + 15,
        pid: recycledPid,
        model: 'Model-B',
        outcome: 'ok',
        durationMs: 15,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    // Process A crashed 5 minutes earlier without writing an `exit` record (`exitTs = null`, `lastTs = T0 - 300_000`);
    // Process B has not written its runtime record to SQLite yet.
    write(
      join(base, 'runtime', `2027-01-15-${recycledPid}.jsonl`),
      [
        JSON.stringify({ v: 1, k: 'proc', ts: startedA, pid: recycledPid, startedAt: startedA, host: 'desktop' }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 590_000,
          pid: recycledPid,
          startedAt: startedA,
          model: 'Crashed-Model',
          capability: 'chat',
          ms: 900,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: lastTsA,
          pid: recycledPid,
          startedAt: startedA,
          model: 'Crashed-Model',
          turns: 3,
          blockCapacity: 2048,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setupText = zipOf(result.body.path).get('setup.json')!.toString('utf8');
    expect(setupText).not.toContain('Crashed-Model');
    expect(setupText).not.toContain(`${startedA}-${recycledPid}`);
    const setup = JSON.parse(setupText) as {
      engine: {
        runtime: { procs: unknown[]; loads: unknown[]; sched: unknown[] };
      };
    };
    expect(setup.engine.runtime).toEqual({ procs: [], loads: [], sched: [] });
  });

  it('excludes earlier historical runtime_loads for unknown-model traces while keeping in-window loads', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const procStartedAt = T0 - 120_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 't-unknown-load-bound',
        ts: T0 + 15,
        pid: livePid,
        model: null,
        modelId: null,
        outcome: 'ok',
        durationMs: 15,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    write(
      join(base, 'runtime', `2027-01-15-${livePid}.jsonl`),
      [
        JSON.stringify({ v: 1, k: 'proc', ts: procStartedAt, pid: livePid, startedAt: procStartedAt, host: 'desktop' }),
        // Unrelated pre-session load + sched before `startTs = T0`: must be excluded.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 60_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Old-Model',
          capability: 'chat',
          ms: 700,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 - 59_500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Old-Model',
          queued: 0,
          running: 0,
          waiting: 0,
          blockCapacity: 512,
          blockSize: 32,
          blocksUsed: 0,
          memoryCapacityBytes: 1_000_000_000,
          memoryUsedBytes: 0,
        }),
        // In-window load + sched within `[T0, T0 + 15 + SCHED_AFTER_SLACK_MS]`: must be included.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 5,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Active-Model',
          capability: 'chat',
          ms: 1100,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Active-Model',
          queued: 0,
          running: 0,
          waiting: 0,
          blockCapacity: 1024,
          blockSize: 32,
          blocksUsed: 4,
          memoryCapacityBytes: 2_000_000_000,
          memoryUsedBytes: 8_000_000,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setupText = zipOf(result.body.path).get('setup.json')!.toString('utf8');
    expect(setupText).not.toContain('Old-Model');
    const setup = JSON.parse(setupText) as {
      engine: {
        runtime: {
          procs: Array<{ procKey: string }>;
          loads: Array<{ procKey: string; ts: number; model: string }>;
          sched: Array<{ procKey: string; ts: number; model: string }>;
        };
      };
    };
    const procKey = `${procStartedAt}-${livePid}`;
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).toEqual([procKey]);
    expect(setup.engine.runtime.loads.map((l) => ({ procKey: l.procKey, ts: l.ts, model: l.model }))).toEqual([
      { procKey, ts: T0 + 5, model: 'Active-Model' },
    ]);
    expect(setup.engine.runtime.sched.map((s) => ({ procKey: s.procKey, ts: s.ts, model: s.model }))).toEqual([
      { procKey, ts: T0 + 500, model: 'Active-Model' },
    ]);
  });

  it('excludes pre-reload runtime_sched counters from an earlier load of the same model', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const procStartedAt = T0 - 120_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 't-post-reload',
        ts: T0 + 15,
        pid: livePid,
        model: 'Model-Reload',
        modelId: 'Model-Reload',
        outcome: 'ok',
        durationMs: 15,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    write(
      join(base, 'runtime', `2027-01-15-${livePid}.jsonl`),
      [
        JSON.stringify({ v: 1, k: 'proc', ts: procStartedAt, pid: livePid, startedAt: procStartedAt, host: 'desktop' }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 60_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-Reload',
          capability: 'chat',
          ms: 900,
          ok: true,
        }),
        // Stale sched from the previous load BEFORE the reload at `T0 - 5_000`.
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 - 30_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-Reload',
          queued: 0,
          running: 0,
          waiting: 0,
          blockCapacity: 512,
          blockSize: 32,
          blocksUsed: 99,
          memoryCapacityBytes: 1_000_000_000,
          memoryUsedBytes: 500_000_000,
        }),
        // Reload before Session A; no post-reload sched yet.
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 5_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-Reload',
          capability: 'chat',
          ms: 850,
          ok: true,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setup = JSON.parse(zipOf(result.body.path).get('setup.json')!.toString('utf8')) as {
      engine: {
        runtime: {
          loads: Array<{ ts: number; model: string }>;
          sched: unknown[];
        };
      };
    };
    expect(setup.engine.runtime.loads.map((l) => ({ ts: l.ts, model: l.model }))).toEqual([
      { ts: T0 - 5_000, model: 'Model-Reload' },
    ]);
    expect(setup.engine.runtime.sched).toEqual([]);
  });

  it('caps known-model runtime_sched at a subsequent reload within the settle window', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const procStartedAt = T0 - 60_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 't-before-next-reload',
        ts: T0 + 20,
        pid: livePid,
        model: 'Model-Swap',
        modelId: 'Model-Swap',
        outcome: 'ok',
        durationMs: 20,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    write(
      join(base, 'runtime', `2027-01-15-${livePid}.jsonl`),
      [
        JSON.stringify({ v: 1, k: 'proc', ts: procStartedAt, pid: livePid, startedAt: procStartedAt, host: 'desktop' }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 5_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-Swap',
          capability: 'chat',
          ms: 800,
          ok: true,
        }),
        // Original load's settle snapshot: must be selected.
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-Swap',
          blockCapacity: 1024,
          allocatedBlocks: 12,
          completed: 7,
          memoryCapacityBytes: 2_000_000_000,
        }),
        // Same model reloads 5 seconds after the final trace (within the 10s settle slack).
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 + 5_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-Swap',
          capability: 'chat',
          ms: 900,
          ok: true,
        }),
        // Post-reload snapshot with reset counters / different pool sizing: must be excluded.
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 5_500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'Model-Swap',
          blockCapacity: 2048,
          allocatedBlocks: 0,
          completed: 0,
          memoryCapacityBytes: 4_000_000_000,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    const result = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [], check: null });
    if (!result.ok) throw new Error(result.code);
    const setup = JSON.parse(zipOf(result.body.path).get('setup.json')!.toString('utf8')) as {
      engine: {
        runtime: {
          loads: Array<{ ts: number; model: string }>;
          sched: Array<{
            ts: number;
            model: string;
            blockCapacity: number;
            allocatedBlocks: number;
            completed: number;
          }>;
        };
      };
    };
    expect(setup.engine.runtime.loads.map((l) => ({ ts: l.ts, model: l.model }))).toEqual([
      { ts: T0 - 5_000, model: 'Model-Swap' },
    ]);
    expect(
      setup.engine.runtime.sched.map((s) => ({
        ts: s.ts,
        model: s.model,
        blockCapacity: s.blockCapacity,
        allocatedBlocks: s.allocatedBlocks,
        completed: s.completed,
      })),
    ).toEqual([{ ts: T0 + 500, model: 'Model-Swap', blockCapacity: 1024, allocatedBlocks: 12, completed: 7 }]);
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

  it('exports sidecar use_tool BROWSER_SHOT screenshots when Pictures is on, withholds when off, excludes rewound calls, and blocks secrets in sidecar bytes', async () => {
    const rt = start(false);
    const chatRoot = join(home, '.mlx-node', 'chat');
    const shotsDir = join(chatRoot, 'browser-shots');
    const chatCwd = join(chatRoot, 'chat-workspace');
    const chatDir = sessionDir(join(chatRoot, 'chat-agent'), chatCwd, CHAT_ID);
    const header = formatShotText({
      url: 'https://shop.example/item',
      title: 'Item',
      width: 1280,
      height: 800,
    });
    const jpegHeader = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46]);
    const cleanJpeg = Buffer.concat([
      jpegHeader,
      Buffer.from(Array.from({ length: 80 }, (_, i) => (i * 19 + 5) & 0xff)),
    ]);
    const secretJpeg = Buffer.concat([
      jpegHeader,
      Buffer.from(`EXIF ${EXA_KEY} `),
      Buffer.from(Array.from({ length: 80 }, (_, i) => (i * 23 + 7) & 0xff)),
    ]);
    const rewoundJpeg = Buffer.concat([
      jpegHeader,
      Buffer.from(Array.from({ length: 80 }, (_, i) => (i * 29 + 11) & 0xff)),
    ]);
    const shotUpdate = (at: number, toolCallId: string): string =>
      line(CHAT_ID, at, {
        sessionUpdate: 'tool_call_update',
        toolCallId,
        status: 'completed',
        rawOutput: {
          type: 'MCP',
          server_name: 'mlx_browser',
          tool_name: 'browser_screenshot',
          output: { OkayOutput: `${header}\n[image content will be provided separately]` },
        },
      });
    const rewindLine = JSON.stringify({
      timestamp: Math.floor((T0 + 50) / 1000),
      method: '_x.ai/session/update',
      params: {
        sessionId: CHAT_ID,
        update: { sessionUpdate: 'rewind_marker', target_prompt_index: 1 },
        _meta: { agentTimestampMs: T0 + 50 },
      },
    });
    write(
      join(chatDir, 'updates.jsonl'),
      [
        line(CHAT_ID, T0, { ...chunk('user_message_chunk', 'take shots'), _meta: { promptIndex: 0 } }),
        shotUpdate(T0 + 10, 'call_clean_shot'),
        shotUpdate(T0 + 20, 'call_secret_shot'),
        line(CHAT_ID, T0 + 30, { ...chunk('user_message_chunk', 'cut me'), _meta: { promptIndex: 1 } }),
        shotUpdate(T0 + 40, 'call_rewound_shot'),
        rewindLine,
      ].join('\n') + '\n',
    );
    expect(
      writeBrowserShot(shotsDir, CHAT_ID, 'call_clean_shot', {
        mimeType: 'image/jpeg',
        data: cleanJpeg.toString('base64'),
      }),
    ).toBe(cleanJpeg.length);
    expect(
      writeBrowserShot(shotsDir, CHAT_ID, 'call_secret_shot', {
        mimeType: 'image/jpeg',
        data: secretJpeg.toString('base64'),
      }),
    ).toBe(secretJpeg.length);
    expect(
      writeBrowserShot(shotsDir, CHAT_ID, 'call_rewound_shot', {
        mimeType: 'image/jpeg',
        data: rewoundJpeg.toString('base64'),
      }),
    ).toBe(rewoundJpeg.length);

    const body = await scan(rt, CHAT_ID);
    // Only the clean non-rewound sidecar shot counts as an exportable picture; the secret shot records a finding.
    expect(body.pictures).toBe(1);
    expect(body.findings.some((f) => f.kind === 'secret')).toBe(true);

    // Pictures ON: clean shot exported to pictures/1.jpg; secret shot withheld; rewound shot absent.
    const on = await save(
      rt,
      { snapshot: body.snapshot, contents: ['conversation', 'pictures'], keep: [], extra: [], check: null },
      CHAT_ID,
    );
    if (!on.ok) throw new Error(on.code);
    const filesOn = zipOf(on.body.path);
    expect(filesOn.get('pictures/1.jpg')?.equals(cleanJpeg)).toBe(true);
    expect(filesOn.has('pictures/2.jpg')).toBe(false);
    const updatesOn = filesOn.get('conversation/updates.jsonl')!.toString('utf8');
    expect(updatesOn).toContain('pictures/1.jpg');
    expect(updatesOn).toContain('[picture not exported]');
    expect(updatesOn).not.toContain('call_rewound_shot');
    expect(updatesOn).not.toContain(EXA_KEY);

    // Pictures OFF: zero pictures in zip; both non-rewound shots replaced with [picture not exported].
    const off = await save(
      rt,
      { snapshot: body.snapshot, contents: ['conversation'], keep: [], extra: [], check: null },
      CHAT_ID,
    );
    if (!off.ok) throw new Error(off.code);
    const filesOff = zipOf(off.body.path);
    expect([...filesOff.keys()].some((k) => k.startsWith('pictures/'))).toBe(false);
    const updatesOff = filesOff.get('conversation/updates.jsonl')!.toString('utf8');
    expect(updatesOff).not.toContain('pictures/1.jpg');
    expect(updatesOff).toContain('[picture not exported]');
    expect(updatesOff).not.toContain('[image content will be provided separately]');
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
