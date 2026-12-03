/**
 * Export for debug end to end through the runtime: a temp home seeded with a Work session (a provider key, the
 * inference token, the GitHub token, an email, the home folder, a private path, a command log, a subagent, a picture,
 * engine trace rows) and a Chat session. The zip is read back with `unzip` and with a small reader here.
 */

import { execFileSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { inflateRawSync } from 'node:zlib';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { ApiRequest } from '../src/api/context.js';
import { routeThreadFor } from '../src/api/dispatch.js';
import { handleReveal, readExportSaveBody, readRevealBody } from '../src/api/handlers/export.js';
import type { InferenceEndpoint } from '../src/chat/agent/endpoint.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import { exportName } from '../src/export/export.js';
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

function start(reveal: boolean): DashboardRuntime {
  const { agentHome, chatRoot } = seed();
  const secrets = new MemorySecretStore();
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
      readEndpoint: async () => endpoint,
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
    expect(body.agent).toEqual({ live: false, busy: false });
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
    expect(readme).toContain('- Agent check: not run.');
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
    });
    if (!result.ok) throw new Error(result.code);
    expect(result.body.canReveal).toBe(true);
    const files = zipOf(result.body.path);
    const updates = files.get('conversation/updates.jsonl')!.toString('utf8');
    expect(updates).toContain(EMAIL);
    expect(updates).not.toContain('LEAKCANARY');
    expect(updates).toContain('[codename_1], mail');
    expect(updates).toContain('pictures/1.png');
    expect(files.get('pictures/1.png')!.equals(Buffer.from(PNG.repeat(4), 'base64'))).toBe(true);
    expect([...files.keys()].some((k) => k.startsWith('agent/') || k.startsWith('subagents/'))).toBe(false);
    // The message and its line in transcript.md.
    expect(result.body.redactions.codename).toBe(2);
    const second = await save(rt, { snapshot: body.snapshot, contents: ['setup'], keep: [], extra: [] });
    if (!second.ok) throw new Error(second.code);
    expect(second.body.name).not.toBe(result.body.name);
    expect(readdirSync(downloads).sort()).toEqual([result.body.name, second.body.name].sort());
  });

  it('exports a Chat session from the Chat home', async () => {
    const rt = start(false);
    const body = await scan(rt, CHAT_ID);
    const result = await save(
      rt,
      { snapshot: body.snapshot, contents: ['conversation', 'setup'], keep: [], extra: [] },
      CHAT_ID,
    );
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    expect(files.get('conversation/updates.jsonl')!.toString('utf8')).toContain('hello from chat');
    expect(JSON.parse(files.get('setup.json')!.toString('utf8'))).toMatchObject({ session: { mode: 'chat' } });
  });

  it('validates bodies strictly and answers 404, 409 and 400 in their places', async () => {
    const rt = start(false);
    const body = await scan(rt);
    const ok = { snapshot: body.snapshot, contents: ['conversation'], keep: [], extra: [] };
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
