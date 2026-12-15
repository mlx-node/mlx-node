/**
 * Export for debug end to end through the runtime: a temp home seeded with a Work session (a provider key, the
 * inference token, the GitHub token, an email, the home folder, a private path, a command log, a subagent, a picture,
 * engine trace rows) and a Chat session. The zip is read back with `unzip` and with a small reader here.
 */

import { execFileSync } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  truncateSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { inflateRawSync } from 'node:zlib';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { AgentSessionsReader } from '../src/agent-sessions/reader.js';
import type { ApiRequest } from '../src/api/context.js';
import { routeThreadFor } from '../src/api/dispatch.js';
import { handleReveal, readExportSaveBody, readRevealBody } from '../src/api/handlers/export.js';
import type { InferenceEndpoint } from '../src/chat/agent/endpoint.js';
import { writeBrowserShot } from '../src/chat/browser-shots.js';
import type { BrowserControl } from '../src/chat/browser/main-wire.js';
import { formatShotText } from '../src/chat/browser/result-text.js';
import { MemorySecretStore, type SecretStore } from '../src/chat/providers/secrets.js';
import { openDashboardDb } from '../src/db/open.js';
import { exportName, saveFile, takeSnapshot } from '../src/export/export.js';
import { EXPORT_GROUPS } from '../src/export/types.js';
import type { ExportSaveResponse, ExportScanResponse } from '../src/export/types.js';
import { writeZip, ZipTooLargeError } from '../src/export/zip.js';
import { ingestRuntime } from '../src/ingest/runtime.js';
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
    baseEnv?: NodeJS.ProcessEnv;
    traceDir?: string;
    nativeErrorFile?: () => string | null;
    probeHostGpu?: () => Promise<{ backend: string; totalMemoryBytes: number; isUnifiedMemory?: boolean } | undefined>;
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
    ...(keys.traceDir !== undefined ? { traceDir: keys.traceDir } : {}),
    ...(keys.nativeErrorFile !== undefined ? { nativeErrorFile: keys.nativeErrorFile } : {}),
    probeHostGpu: keys.probeHostGpu ?? (async () => undefined),
    chat: {
      tempRoots: [],
      root: chatRoot,
      homeDir: home,
      baseEnv: keys.baseEnv ?? { HOME: home, PATH: '/usr/bin:/bin' },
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
        'metrics/perf_summary.json',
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
      omissions: Array<{ path: string; reason: string; bytes?: number; limit?: number }>;
    };
    expect(manifest.files.map((f) => f.path)).not.toContain('README.md');
    expect(manifest.redactions.secret).toBeGreaterThanOrEqual(4);
    expect(manifest.omissions).toContainEqual(
      expect.objectContaining({ path: 'terminal/cmd-2.log', reason: 'truncated' }),
    );
    const readme = files.get('README.md')!.toString('utf8');
    expect(readme).toContain('Read every file before you share this zip.');
    expect(readme).toContain('## Perf snapshot');
    expect(readme).toContain('## Omissions');
    expect(readme).toContain('terminal/cmd-2.log');
    expect(readme).toContain('metrics/perf_summary.json');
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
        errorCode: null,
        phase: 'prefill',
        endpoint: 'messages',
        dispatch: 'start',
        durationMs: 32,
        finishReason: null,
        promptTokens: null,
        prefillDoneTokens: null,
        memActiveBytes: null,
        memPeakBytes: null,
        concurrency: null,
        ctxWindow: null,
        queueMs: null,
        loadWaitMs: null,
        waitMs: null,
        slotMs: null,
        prepareMs: null,
        inSession: false,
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
        backend: null,
        gpuName: null,
        gpuCoreCount: null,
        appleGpuGen: null,
        metalNax: null,
        cudaSmMajor: null,
        cudaSmMinor: null,
        isUnifiedMemory: null,
        mlxVersion: null,
        gitSha: null,
        envFlags: null,
        firstTs: T0 - 4000,
        lastTs: T0 + 500,
        exitTs: null,
        uptimeMs: null,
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
    // Also seed a trace inside the rewound span [T0 + 100_000, T0 + 120_000]: must be excluded from traces.jsonl & perf_summary.json!
    write(
      join(base, 'traces', '2027-01-15-rewound.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 'trace-rewound-in-span',
        ts: T0 + 115_000,
        model: 'qwen3.5-27b',
        outcome: 'error',
        errorCode: 'E_REWOUND',
        durationMs: 2000,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 2,
      })}\n`,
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
      expect(data.toString('utf8'), name).not.toContain('trace-rewound-in-span');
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

  it('exports hardware fingerprint, live extended mem/work/loading/unhealthy/lastLoad, runtime series + deltas, governor redaction, native_errors.log, and perf_summary.json', async () => {
    const nativeErrPath = join(base, 'native-errors.log');
    // > 64 KiB native error log with a secret & private path in the tail.
    const filler = `${'0'.repeat(120)}\n`.repeat(700);
    write(nativeErrPath, `${filler}FATAL mmap ${home}/models/q/weights.gguf failed for ${USER} key ${EXA_KEY}\n`);

    const rt = start(false, {
      baseEnv: { HOME: home, PATH: '/usr/bin:/bin', MLX_NATIVE_ERROR_FILE: nativeErrPath },
      probeHostGpu: async () => ({ backend: 'cuda', totalMemoryBytes: 24 * 1024 ** 3, isUnifiedMemory: false }),
    });
    const livePid = process.pid;
    const procStartedAt = T0 - 30_000;
    const now = Date.now();

    // Mark /perf-metrics enabled in composer/<id>.json
    write(
      join(home, '.mlx-node', 'chat', 'composer', `${WORK_ID}.json`),
      JSON.stringify({ queue: [], perfMetrics: true }),
    );

    // Seed session traces: 1 ok perf-metrics trace + 1 session error trace + 1 unrelated global error trace
    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      [
        JSON.stringify({
          v: 2,
          traceId: 't-perf-1',
          ts: T0 + 2_000,
          pid: livePid,
          model: 'qwen3.5-27b',
          modelId: 'qwen3.5-27b',
          outcome: 'ok',
          endpoint: 'messages',
          stream: true,
          dispatch: 'start',
          finishReason: 'stop',
          durationMs: 2_000,
          ttftMs: 420,
          prefillMs: 300,
          prefillTokens: 900,
          decodeElapsedMs: 1580,
          decodeTps: 50.6,
          promptTokens: 900,
          cachedTokens: 0,
          outputTokens: 80,
          memActiveBytes: 18_000_000_000,
          memPeakBytes: 21_000_000_000,
          memCacheBytes: 1_000_000_000,
          pipelinesCreated: 2,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 0,
          perfMetrics: true,
          turnConfig: { kvFormat: 'int8', paged: true, modelVariant: '4bit', modelFormat: 'mlx' },
          itlMs: { samples: 79, mean: 19.5, p50: 18.2, p95: 35.0, p99: 80.0, max: 620, stallsOver500Ms: 1 },
          ttftPartsMs: { ownPrefill: 300, claimWait: 20, decode: 0, otherPrefill: 0 },
          profilePhases: [{ name: 'decode_step', totalMs: 1400, avgUsPerToken: 17500, count: 80 }],
          turnMem: { physFootprint: 22_000_000_000, swapUsed: 128_000_000, diskReadBytesDelta: 4_000_000 },
          turnGovDelta: {
            replans: 1,
            resourceSuspensions: 0,
            resourceTimeouts: 0,
            deniedReservations: 0,
            metalOutOfMemory: 0,
            publicationsRefused: 0,
          },
        }),
        JSON.stringify({
          v: 2,
          traceId: 't-sess-err',
          ts: T0 + 3_000,
          pid: livePid,
          model: 'qwen3.5-27b',
          outcome: 'error',
          errorKind: 'exception',
          errorCode: 'E_CTX_OVERFLOW',
          failPhase: 'prefill',
          endpoint: 'messages',
          dispatch: 'continue',
          durationMs: 125.4,
          promptTokens: 4000,
          prefillDoneTokens: 512,
          ctxWindow: 131072,
          concurrency: 2,
          queueMs: 10.2,
          slotMs: 15.6,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 1,
        }),
        JSON.stringify({
          v: 2,
          traceId: 't-global-err',
          ts: T0 + 9_000,
          pid: livePid,
          model: 'other-model',
          outcome: 'error',
          errorKind: 'finish_error',
          errorCode: 'E_OTHER',
          failPhase: 'decode',
          durationMs: 40,
          clientSession: '01b30000-0000-7000-8000-000000009999',
          clientCall: 'turn',
          clientTurn: 0,
        }),
      ].join('\n') + '\n',
    );

    // Seed runtime JSONL: proc with hardware cols, load, samples, baseline + in-window sched, baseline + in-window gov with path/secret in decisions[]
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
          version: '0.0.31',
          port: 54321,
          chip: 'RTX 4090',
          wiredLimitBytes: 22_000_000_000,
          totalMemBytes: 64_000_000_000,
          backend: 'cuda',
          gpuName: 'NVIDIA GeForce RTX 4090',
          gpuCoreCount: 128,
          cudaSmMajor: 8,
          cudaSmMinor: 9,
          isUnifiedMemory: false,
          mlxVersion: '0.26.2',
        }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 15_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'qwen3.5-27b',
          modelType: 'qwen3_5',
          capability: 'chat',
          ms: 3500,
          ok: true,
        }),
        // Pre-session baseline sched snapshot
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 - 5_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'qwen3.5-27b',
          globalSteps: 100,
          admitted: 2,
          completed: 2,
          preemptions: 1,
          preemptionsRecompute: 1,
          preemptionsSsd: 0,
          admissionDeferredBlocks: 0,
          admissionDeferredState: 0,
          rowsAllocEvicted: 0,
          ssdRestoreBytes: 0,
          ssdRestoreWaitMs: 0,
          prefillTokens: 500,
          prefillMicros: 100_000,
          replans: 1,
          turns: 2,
          occHist: [[1, 100]],
        }),
        // In-window sched snapshot (deltas: steps +80, preemptions +2, prefillTokens +900, replans +1, occHist +[[1,60],[2,20]])
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 3_500,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'qwen3.5-27b',
          globalSteps: 180,
          admitted: 4,
          completed: 3,
          preemptions: 3,
          preemptionsRecompute: 2,
          preemptionsSsd: 1,
          admissionDeferredBlocks: 1,
          admissionDeferredState: 0,
          rowsAllocEvicted: 2,
          ssdRestoreBytes: 16384,
          ssdRestoreWaitMs: 120.5,
          prefillTokens: 1400,
          prefillMicros: 400_000,
          replans: 2,
          turns: 4,
          occHist: [
            [1, 160],
            [2, 20],
          ],
        }),
        // Runtime samples in window
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: T0 + 500,
          pid: livePid,
          startedAt: procStartedAt,
          busy: true,
          health: 'ok',
          memActive: 17_000_000_000,
          memPeak: 20_000_000_000,
          memCache: 1_000_000_000,
          rss: 21_000_000_000,
          physFootprint: 20_500_000_000,
          peakPhysFootprint: 21_500_000_000,
          swapUsed: 100_000_000,
          swapTotal: 4_000_000_000,
          diskReadBytes: 10_000_000,
          memorystatusLevel: 85,
          freeVramBytes: 4_500_000_000,
          dropped: 0,
          pipelinesCreatedWhileServing: 2,
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: T0 + 2_500,
          pid: livePid,
          startedAt: procStartedAt,
          busy: true,
          health: 'ok',
          memActive: 19_000_000_000,
          memPeak: 21_500_000_000,
          memCache: 1_200_000_000,
          rss: 23_000_000_000,
          physFootprint: 22_000_000_000,
          peakPhysFootprint: 22_500_000_000,
          swapUsed: 200_000_000,
          swapTotal: 4_000_000_000,
          diskReadBytes: 25_000_000,
          memorystatusLevel: 70,
          freeVramBytes: 2_500_000_000,
          dropped: 0,
          pipelinesCreatedWhileServing: 4,
        }),
        // Baseline + in-window governor snapshots (with sensitive path & secret in decisions[])
        JSON.stringify({
          v: 1,
          k: 'gov',
          ts: T0 - 5_000,
          pid: livePid,
          startedAt: procStartedAt,
          pressure: 'normal',
          hostPressure: 'normal',
          growthAllowed: true,
          limitBytes: 22_000_000_000,
          chargedBytes: 15_000_000_000,
          headroomBytes: 7_000_000_000,
          replans: 1,
          resourceSuspensions: 0,
          resourceResumptions: 0,
          resourceTimeouts: 0,
          capacityExhausted: 0,
          metalOutOfMemory: 0,
          publicationsRefused: 0,
          deniedReservations: 0,
          decisions: ['steady state'],
        }),
        JSON.stringify({
          v: 1,
          k: 'gov',
          ts: T0 + 2_500,
          pid: livePid,
          startedAt: procStartedAt,
          pressure: 'warning',
          hostPressure: 'normal',
          growthAllowed: false,
          limitBytes: 22_000_000_000,
          chargedBytes: 21_000_000_000,
          headroomBytes: 1_000_000_000,
          replans: 2,
          resourceSuspensions: 1,
          resourceResumptions: 1,
          resourceTimeouts: 0,
          capacityExhausted: 0,
          metalOutOfMemory: 0,
          publicationsRefused: 1,
          deniedReservations: 2,
          decodeGapMs: { p50: 18, p99: 80, max: 620 },
          decisions: [`refused publish ${home}/state/file.bin /Volumes/ClientX/a key ${EXA_KEY}`],
        }),
      ].join('\n') + '\n',
    );

    // Seed live heartbeat with hardware fingerprint, extended mem, work.ms, loading, unhealthyModels, lastLoad
    write(
      join(base, 'runtime', `live-${livePid}.json`),
      JSON.stringify({
        v: 3,
        pid: livePid,
        startedAt: procStartedAt,
        ts: now,
        intervalMs: 1000,
        host: 'desktop',
        version: '0.0.31',
        port: 54321,
        backend: 'cuda',
        gpuName: 'NVIDIA GeForce RTX 4090',
        gpuCoreCount: 128,
        cudaSmMajor: 8,
        cudaSmMinor: 9,
        isUnifiedMemory: false,
        mlxVersion: '0.26.2',
        formFactor: 'desktop',
        persistPagedCache: true,
        coldCapture: null,
        health: 'degraded',
        mem: {
          active: 19_000_000_000,
          peak: 21_500_000_000,
          cache: 1_000_000_000,
          wiredLimit: 22_000_000_000,
          rss: 23_000_000_000,
          physFootprint: 22_000_000_000,
          peakPhysFootprint: 22_500_000_000,
          swapUsed: 200_000_000,
          swapTotal: 4_000_000_000,
          diskReadBytes: 25_000_000,
          memorystatusLevel: 70,
          freeVramBytes: 2_500_000_000,
        },
        governor: null,
        unhealthyModels: [{ name: 'bad-model', reason: `panic reading ${home}/weights.bin key ${EXA_KEY}` }],
        lastLoad: {
          label: 'bad-model',
          startedAt: now - 2000,
          finishedAt: now - 1000,
          ok: false,
          error: `open /Volumes/ClientX/bad.gguf failed for ${USER}`,
        },
        work: { ms: { loading: 3500, waiting: 20, prepare: 80, prefill: 300, decode: 1580, running: 0 } },
        rates: { windowMs: 10_000, outputTps: 50.6, prefillTps: 3000 },
        loading: [{ model: 'warming-model', startedAt: now - 500, phase: 'weights', stepsDone: 3, steps: 10 }],
        counters: { ok: 1, error: 1, cancelled: 0, outputTokens: 80, loads: 1, rejected: 0 },
        models: [],
        turns: [
          {
            traceId: 'SECRET-LIVE-TURN',
            model: 'qwen3.5-27b',
            modelId: 'qwen3.5-27b',
            ctxWindow: 131072,
            startedAt: now - 100,
            stream: true,
            dispatch: 'start',
            phase: 'decode',
            waitMs: 1,
            slotMs: 0,
            slotReason: null,
            prepareMs: 5,
            prefillElapsedMs: 10,
            decodeElapsedMs: 50,
            promptTokens: 10,
            cachedTokens: 0,
            prefillTotal: 10,
            prefillDone: 10,
            generatedTokens: 5,
            clientSession: 'other-session-id',
          },
        ],
      }),
    );

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['metrics', 'trace', 'setup', 'subagents'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);

    // Zero secret/path leaks across EVERY exported file!
    const allText = [...files.values()].map((b) => b.toString('utf8')).join('\n');
    for (const secret of [EXA_KEY, home, USER, '/Volumes/ClientX', 'SECRET-LIVE-TURN', '54321', 'source_file']) {
      expect(allText).not.toContain(secret);
    }

    // 1. setup.json hardware, perfMetrics, rich live process, prioritized recentErrors, sched delta
    const setup = JSON.parse(files.get('setup.json')!.toString('utf8')) as Record<string, any>;
    expect(setup.hardware).toMatchObject({
      gpu: {
        backend: 'cuda',
        name: 'NVIDIA GeForce RTX 4090',
        coreCount: 128,
        cudaSm: '8.9',
        totalMemoryBytes: 24 * 1024 ** 3,
        freeMemoryBytes: 2_500_000_000,
        isUnifiedMemory: false,
        mlxVersion: '0.26.2',
      },
    });
    expect(typeof setup.hardware.diskFreeBytes === 'number' || setup.hardware.diskFreeBytes === null).toBe(true);
    expect(setup.session.perfMetrics).toEqual({ enabled: true, tracedPerfTurns: 1 });
    expect(setup.engine.processes[0]).toMatchObject({
      backend: 'cuda',
      gpuName: 'NVIDIA GeForce RTX 4090',
      cudaSmMajor: 8,
      cudaSmMinor: 9,
      mem: {
        physFootprint: 22_000_000_000,
        peakPhysFootprint: 22_500_000_000,
        swapUsed: 200_000_000,
        freeVramBytes: 2_500_000_000,
      },
      work: { ms: { loading: 3500, waiting: 20, prepare: 80, prefill: 300, decode: 1580, running: 0 } },
      loading: [{ model: 'warming-model', phase: 'weights', stepsDone: 3, steps: 10 }],
    });
    expect(setup.engine.processes[0].unhealthyModels[0].reason).not.toContain(EXA_KEY);
    expect(setup.engine.processes[0].lastLoad.error).not.toContain('ClientX');
    expect(setup.engine.processes[0]).not.toHaveProperty('turns');
    expect(setup.engine.processes[0]).not.toHaveProperty('port');

    // Session error comes FIRST with inSession: true, then global error with inSession: false
    expect(setup.engine.recentErrors[0]).toMatchObject({
      model: 'qwen3.5-27b',
      errorCode: 'E_CTX_OVERFLOW',
      promptTokens: 4000,
      prefillDoneTokens: 512,
      concurrency: 2,
      ctxWindow: 131072,
      inSession: true,
    });
    expect(setup.engine.recentErrors[1]).toMatchObject({
      model: 'other-model',
      errorCode: 'E_OTHER',
      inSession: false,
    });

    // Sched delta in setup.json
    expect(setup.engine.runtime.sched[0]).toMatchObject({
      prefillTokens: 1400,
      prefillMicros: 400_000,
      replans: 2,
      delta: {
        baselineTs: T0 - 5_000,
        globalSteps: 80,
        preemptions: 2,
        preemptionsRecompute: 1,
        preemptionsSsd: 1,
        admissionDeferredBlocks: 1,
        rowsAllocEvicted: 2,
        ssdRestoreBytes: 16384,
        ssdRestoreWaitMs: 120.5,
        prefillTokens: 900,
        prefillMicros: 300_000,
        replans: 1,
        turns: 2,
        occHistDelta: [
          [1, 60],
          [2, 20],
        ],
      },
    });

    // 2. runtime_samples.jsonl, runtime_sched.jsonl, runtime_governor.jsonl
    const sampleLines = files.get('metrics/runtime_samples.jsonl')!.toString('utf8').trimEnd().split('\n');
    expect(sampleLines).toHaveLength(2);
    expect(JSON.parse(sampleLines[0]!)).toMatchObject({
      phys_footprint: 20_500_000_000,
      free_vram_bytes: 4_500_000_000,
      pipelines_created_while_serving: 2,
    });

    const schedLines = files.get('metrics/runtime_sched.jsonl')!.toString('utf8').trimEnd().split('\n');
    expect(schedLines).toHaveLength(2);
    expect(JSON.parse(schedLines[0]!).ts).toBe(T0 - 5_000);
    expect(JSON.parse(schedLines[1]!).ts).toBe(T0 + 3_500);

    const govLines = files.get('metrics/runtime_governor.jsonl')!.toString('utf8').trimEnd().split('\n');
    expect(govLines).toHaveLength(2);
    const govEnd = JSON.parse(govLines[1]!) as { pressure: string; decodeGapMs: { max: number }; decisions: string[] };
    expect(govEnd.pressure).toBe('warning');
    expect(govEnd.decodeGapMs.max).toBe(620);
    expect(govEnd.decisions[0]).toContain('~/state/file.bin');
    expect(govEnd.decisions[0]).toContain('[secret_');

    // 3. engine/native_errors.log present, redacted, and recorded in manifest.omissions
    const nativeErr = files.get('engine/native_errors.log')!.toString('utf8');
    expect(nativeErr).toContain('FATAL mmap ~/models/q/weights.gguf failed');
    expect(nativeErr).toContain('[secret_');
    const manifest = JSON.parse(files.get('manifest.json')!.toString('utf8')) as {
      omissions: Array<{ path: string; reason: string }>;
    };
    expect(manifest.omissions).toContainEqual(
      expect.objectContaining({ path: 'engine/native_errors.log', reason: 'truncated' }),
    );

    // 4. metrics/perf_summary.json
    const perfSummary = JSON.parse(files.get('metrics/perf_summary.json')!.toString('utf8')) as Record<string, any>;
    expect(perfSummary.session.perfMetricsEnabled).toBe(true);
    expect(perfSummary.session.tracedPerfTurns).toBe(1);
    expect(perfSummary.rollup.memory.minFreeVramBytes).toBe(2_500_000_000);
    expect(perfSummary.rollup.memory.swapDeltaBytes).toBe(100_000_000);
    expect(perfSummary.rollup.schedulerAndGovernor.preemptions).toBe(2);
    expect(perfSummary.rollup.schedulerAndGovernor.resourceSuspensions).toBe(1);
    expect(perfSummary.rollup.schedulerAndGovernor.pipelinesCreated).toBe(2);
    const anomalyKinds = new Set((perfSummary.anomalies as Array<{ kind: string }>).map((a) => a.kind));
    expect(anomalyKinds.has('decode_stalls')).toBe(true);
    expect(anomalyKinds.has('memory_pressure')).toBe(true);
    expect(anomalyKinds.has('scheduler_contention')).toBe(true);
    expect(anomalyKinds.has('pipeline_compile_while_serving')).toBe(true);
    expect(anomalyKinds.has('turn_errors')).toBe(true);
  });

  it('emits engine: offline when live is null but SQLite has runtime history, and engine: null when both are empty', async () => {
    const { agentHome, chatRoot } = seed();
    const db = openDashboardDb(':memory:');
    try {
      const agentSessions = new AgentSessionsReader({ agentHome });
      const chatSessions = new AgentSessionsReader({ agentHome: join(chatRoot, 'chat-agent'), origin: 'chat' });
      const emptyHost = {
        needles: [],
        keysComplete: true,
        names: { home, user: USER, host: HOST },
        setup: {
          portato: '0.0.31',
          platform: 'darwin',
          release: '25.0.0',
          arch: 'arm64',
          chip: 'Apple M4',
          memoryBytes: 64 * 1024 ** 3,
          agent: null,
          models: [],
        },
        engine: null,
      };
      // Both live=null AND SQLite completely empty -> engine: null
      const snapEmpty = takeSnapshot(
        { agentSessions, chatSessions, dash: db, workIds: new Set([WORK_ID]) },
        WORK_ID,
        emptyHost,
      )!;
      const setupEmpty = JSON.parse(snapEmpty.files.find((f) => f.path === 'setup.json')!.raw) as { engine: unknown };
      expect(setupEmpty.engine).toBeNull();

      // Now ingest historical runtime records into SQLite while live is still null -> engine.status === 'offline'
      const rtDir = join(base, 'offline-rt');
      write(
        join(rtDir, '2027-01-15-999.jsonl'),
        `${JSON.stringify({ v: 1, k: 'proc', ts: T0, pid: 999, startedAt: T0 - 1000, host: 'serve', version: '0.0.31' })}\n${JSON.stringify({ v: 1, k: 'load', ts: T0 + 1, pid: 999, startedAt: T0 - 1000, model: 'qwen3.5-27b', capability: 'chat', ms: 1000, ok: true })}\n`,
      );
      await ingestRuntime(db, rtDir);
      const snapOffline = takeSnapshot(
        { agentSessions, chatSessions, dash: db, workIds: new Set([WORK_ID]) },
        WORK_ID,
        emptyHost,
      )!;
      const setupOffline = JSON.parse(snapOffline.files.find((f) => f.path === 'setup.json')!.raw) as {
        engine: { status: string; processes: unknown[]; runtime: { procs: unknown[] } };
      };
      expect(setupOffline.engine.status).toBe('offline');
      expect(setupOffline.engine.processes).toEqual([]);
      expect(setupOffline.engine.runtime.procs).toHaveLength(1);
    } finally {
      db.close();
    }
  });

  it('never reintroduces redacted model, chip, or GPU strings in README.md or any archive entry', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const procStartedAt = T0 - 20_000;
    const extraCodename = 'ProjectFalconSecret';
    const sensitiveModel = `/Volumes/ClientX/models/${extraCodename}-${EXA_KEY}`;
    const sensitiveGpu = `RTX-Custom-${extraCodename}-for-${USER}`;
    const sensitiveChip = `Apple M9 ${extraCodename}`;

    // Overwrite root session summary with sensitive model label.
    const agentHome = join(home, '.mlx-agent');
    const cwd = join(home, 'work', 'proj');
    const dir = sessionDir(agentHome, cwd, WORK_ID);
    write(join(dir, 'summary.json'), summary(WORK_ID, cwd, { current_model_id: sensitiveModel }));

    // Seed trace + runtime proc carrying sensitive model, chip, and GPU names.
    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 't-redacted-1',
        ts: T0 + 1_000,
        pid: livePid,
        model: sensitiveModel,
        modelId: sensitiveModel,
        outcome: 'ok',
        finishReason: 'stop',
        durationMs: 1_000,
        promptTokens: 500,
        outputTokens: 50,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );
    write(
      join(base, 'runtime', `2027-01-15-${livePid}.jsonl`),
      `${JSON.stringify({
        v: 1,
        k: 'proc',
        ts: procStartedAt,
        pid: livePid,
        startedAt: procStartedAt,
        host: 'desktop',
        version: '0.0.31',
        chip: sensitiveChip,
        backend: 'metal',
        gpuName: sensitiveGpu,
        gpuCoreCount: 40,
      })}\n`,
    );

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['metrics', 'setup'],
      keep: [],
      extra: [{ text: extraCodename, kind: 'codename' }],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    const readme = files.get('README.md')!.toString('utf8');
    expect(readme).toContain('## Perf snapshot');
    expect(readme).toContain('[codename_');

    // Assert zero leaks across EVERY file in the archive, including README.md!
    for (const [name, data] of files) {
      const text = data.toString('utf8');
      for (const secret of [extraCodename, EXA_KEY, '/Volumes/ClientX', USER, home, sensitiveModel, sensitiveGpu]) {
        expect(text, `leak of ${secret} in ${name}`).not.toContain(secret);
      }
    }
  });

  it('excludes all subagent data from perf_summary.json, README.md, manifest.json, and setup.json when subagents is unchecked', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const procStartedAt = T0 - 20_000;
    const childOnlyModel = 'child-exclusive-model-99b';
    const childTraceId = 'trace-child-exclusive-777';
    const childErrTraceId = 'trace-child-error-888';

    // Give child its own distinct model in summary.json & updates.jsonl.
    const agentHome = join(home, '.mlx-agent');
    const childCwd = join(agentHome, 'worktrees', 'proj', `subagent-${CHILD_ID}`);
    const childDir = sessionDir(agentHome, childCwd, CHILD_ID);
    write(
      join(childDir, 'summary.json'),
      summary(CHILD_ID, childCwd, {
        session_kind: 'subagent',
        parent_session_id: WORK_ID,
        current_model_id: childOnlyModel,
      }),
    );

    // Seed root trace + child trace (with perf_metrics=1) + child error trace.
    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      [
        JSON.stringify({
          v: 2,
          traceId: 'trace-root-only-1',
          ts: T0 + 1_000,
          pid: livePid,
          model: 'qwen3.5-27b',
          modelId: 'qwen3.5-27b',
          outcome: 'ok',
          finishReason: 'stop',
          durationMs: 1_000,
          promptTokens: 900,
          outputTokens: 60,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 0,
        }),
        JSON.stringify({
          v: 2,
          traceId: childTraceId,
          ts: T0 + 5_000,
          pid: livePid,
          model: childOnlyModel,
          modelId: childOnlyModel,
          outcome: 'ok',
          finishReason: 'stop',
          durationMs: 2_500,
          promptTokens: 1500,
          outputTokens: 120,
          perfMetrics: true,
          clientSession: CHILD_ID,
          clientCall: 'turn',
          clientTurn: 0,
        }),
        JSON.stringify({
          v: 2,
          traceId: childErrTraceId,
          ts: T0 + 6_000,
          pid: livePid,
          model: childOnlyModel,
          outcome: 'error',
          errorKind: 'exception',
          errorCode: 'E_CHILD_ONLY',
          failPhase: 'decode',
          durationMs: 50,
          clientSession: CHILD_ID,
          clientCall: 'turn',
          clientTurn: 1,
        }),
      ].join('\n') + '\n',
    );

    // Seed runtime proc + loads + sched for both root model and child-only model.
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
          version: '0.0.31',
        }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 10_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'qwen3.5-27b',
          capability: 'chat',
          ms: 1000,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'load',
          ts: T0 - 9_000,
          pid: livePid,
          startedAt: procStartedAt,
          model: childOnlyModel,
          capability: 'chat',
          ms: 1200,
          ok: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 1_200,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'qwen3.5-27b',
          globalSteps: 50,
          turns: 1,
        }),
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts: T0 + 5_500,
          pid: livePid,
          startedAt: procStartedAt,
          model: childOnlyModel,
          globalSteps: 99,
          turns: 2,
        }),
      ].join('\n') + '\n',
    );

    const body = await scan(rt);
    expect(body.subagents).toBe(1);

    // Save WITHOUT 'subagents'.
    const rootOnlySave = await save(rt, {
      snapshot: body.snapshot,
      contents: ['conversation', 'metrics', 'trace', 'setup'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!rootOnlySave.ok) throw new Error(rootOnlySave.code);
    const rootFiles = zipOf(rootOnlySave.body.path);

    // Zero child session IDs, child trace IDs, child model names, or child error codes anywhere in the zip!
    for (const [name, data] of rootFiles) {
      const text = data.toString('utf8');
      for (const leak of [CHILD_ID, childTraceId, childErrTraceId, childOnlyModel, 'E_CHILD_ONLY']) {
        expect(text, `subagent leak (${leak}) in ${name}`).not.toContain(leak);
      }
    }
    const rootPerf = JSON.parse(rootFiles.get('metrics/perf_summary.json')!.toString('utf8')) as {
      session: { subagentCount: number; tracedPerfTurns: number };
      rollup: { tokens: { promptTokens: number; outputTokens: number } };
      turns: Array<{ traceId: string; isSubagent: boolean }>;
    };
    expect(rootPerf.session.subagentCount).toBe(0);
    expect(rootPerf.session.tracedPerfTurns).toBe(0);
    expect(rootPerf.turns).toHaveLength(1);
    expect(rootPerf.turns[0]!.traceId).toBe('trace-root-only-1');
    expect(rootPerf.turns[0]!.isSubagent).toBe(false);
    expect(rootPerf.rollup.tokens.promptTokens).toBe(900);
    expect(rootPerf.rollup.tokens.outputTokens).toBe(60);

    const rootReadme = rootFiles.get('README.md')!.toString('utf8');
    expect(rootReadme).toContain('0 subagent(s)');

    const rootSetup = JSON.parse(rootFiles.get('setup.json')!.toString('utf8')) as {
      session: { perfMetrics: { tracedPerfTurns: number } };
      engine: {
        recentErrors: unknown[];
        runtime: { loads: Array<{ model: string }>; sched: Array<{ model: string }> };
      };
    };
    expect(rootSetup.session.perfMetrics.tracedPerfTurns).toBe(0);
    expect(rootSetup.engine.recentErrors).toEqual([]);
    expect(rootSetup.engine.runtime.loads.map((l) => l.model)).toEqual(['qwen3.5-27b']);
    expect(rootSetup.engine.runtime.sched.map((s) => s.model)).toEqual(['qwen3.5-27b']);

    // Saving the same snapshot WITH 'subagents' DOES include child data.
    const withSubSave = await save(rt, {
      snapshot: body.snapshot,
      contents: ['metrics', 'subagents', 'setup'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!withSubSave.ok) throw new Error(withSubSave.code);
    const withSubFiles = zipOf(withSubSave.body.path);
    const fullPerf = JSON.parse(withSubFiles.get('metrics/perf_summary.json')!.toString('utf8')) as {
      session: { subagentCount: number };
      turns: Array<{ traceId: string; isSubagent: boolean }>;
    };
    expect(fullPerf.session.subagentCount).toBe(1);
    expect(fullPerf.turns.some((t) => t.isSubagent && t.traceId === childTraceId)).toBe(true);
  });

  it('caps > 512 runtime_gov and runtime_sched rows via bounded SQL while preserving baseline-to-latest deltas and manifest omissions', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const procStartedAt = T0 - 60_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      `${JSON.stringify({
        v: 2,
        traceId: 't-long-session',
        ts: T0 + 10_000,
        pid: livePid,
        model: 'qwen3.5-27b',
        modelId: 'qwen3.5-27b',
        outcome: 'ok',
        finishReason: 'stop',
        durationMs: 10_000, // [T0, T0 + 10_000]
        promptTokens: 1000,
        outputTokens: 100,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    const runtimeLines: string[] = [
      JSON.stringify({
        v: 1,
        k: 'proc',
        ts: procStartedAt,
        pid: livePid,
        startedAt: procStartedAt,
        host: 'desktop',
        version: '0.0.31',
      }),
      JSON.stringify({
        v: 1,
        k: 'load',
        ts: T0 - 20_000,
        pid: livePid,
        startedAt: procStartedAt,
        model: 'qwen3.5-27b',
        capability: 'chat',
        ms: 1500,
        ok: true,
      }),
      // Baseline sched snapshot (ts <= T0)
      JSON.stringify({
        v: 1,
        k: 'sched',
        ts: T0 - 5_000,
        pid: livePid,
        startedAt: procStartedAt,
        model: 'qwen3.5-27b',
        globalSteps: 100,
        admitted: 1,
        completed: 1,
        preemptions: 1,
        preemptionsRecompute: 1,
        preemptionsSsd: 0,
        admissionDeferredBlocks: 0,
        admissionDeferredState: 0,
        rowsAllocEvicted: 0,
        ssdRestoreBytes: 0,
        ssdRestoreWaitMs: 0,
        prefillTokens: 200,
        prefillMicros: 50_000,
        replans: 10,
        turns: 1,
        occHist: [[1, 100]],
      }),
      // Baseline gov snapshot (ts <= T0)
      JSON.stringify({
        v: 1,
        k: 'gov',
        ts: T0 - 5_000,
        pid: livePid,
        startedAt: procStartedAt,
        pressure: 'normal',
        hostPressure: 'normal',
        growthAllowed: true,
        limitBytes: 22_000_000_000,
        chargedBytes: 10_000_000_000,
        headroomBytes: 12_000_000_000,
        replans: 10,
        resourceSuspensions: 0,
        resourceResumptions: 0,
        resourceTimeouts: 0,
        capacityExhausted: 0,
        metalOutOfMemory: 0,
        publicationsRefused: 0,
        deniedReservations: 0,
      }),
    ];

    // Emit 600 in-window sched rows and 600 in-window gov rows (OOM & final counters happen AFTER row 512!).
    for (let i = 1; i <= 600; i++) {
      const ts = T0 + i * 10;
      const lateBump = i >= 590 ? 1 : 0;
      const finalSteps = 100 + i;
      const finalPreemptions = 1 + (i >= 590 ? 5 : 0);
      runtimeLines.push(
        JSON.stringify({
          v: 1,
          k: 'sched',
          ts,
          pid: livePid,
          startedAt: procStartedAt,
          model: 'qwen3.5-27b',
          globalSteps: finalSteps,
          admitted: 1 + (i === 600 ? 3 : 1),
          completed: 1 + (i === 600 ? 3 : 1),
          preemptions: finalPreemptions,
          preemptionsRecompute: finalPreemptions,
          preemptionsSsd: 0,
          admissionDeferredBlocks: 0,
          admissionDeferredState: 0,
          rowsAllocEvicted: 0,
          ssdRestoreBytes: 0,
          ssdRestoreWaitMs: 0,
          prefillTokens: 200 + i * 2,
          prefillMicros: 50_000 + i * 100,
          replans: 10 + (i === 600 ? 15 : Math.min(2, i)),
          turns: 1 + (i === 600 ? 1 : 0),
          occHist: [[1, finalSteps]],
        }),
      );
      runtimeLines.push(
        JSON.stringify({
          v: 1,
          k: 'gov',
          ts,
          pid: livePid,
          startedAt: procStartedAt,
          pressure: lateBump > 0 ? 'critical' : 'normal',
          hostPressure: 'normal',
          growthAllowed: lateBump === 0,
          limitBytes: 22_000_000_000,
          chargedBytes: 15_000_000_000,
          headroomBytes: 7_000_000_000,
          replans: 10 + (i === 600 ? 15 : Math.min(2, i)),
          resourceSuspensions: lateBump ? 2 : 0,
          resourceResumptions: lateBump ? 2 : 0,
          resourceTimeouts: 0,
          capacityExhausted: 0,
          metalOutOfMemory: lateBump,
          publicationsRefused: lateBump ? 3 : 0,
          deniedReservations: lateBump ? 4 : 0,
        }),
      );
    }

    write(join(base, 'runtime', `2027-01-15-${livePid}.jsonl`), `${runtimeLines.join('\n')}\n`);

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['metrics', 'setup'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);

    // 1. Both series are capped at exactly 512 rows, keeping baseline first and latest endpoint last!
    const govLines = files.get('metrics/runtime_governor.jsonl')!.toString('utf8').trimEnd().split('\n');
    expect(govLines).toHaveLength(512);
    expect(JSON.parse(govLines[0]!).ts).toBe(T0 - 5_000);
    expect(JSON.parse(govLines[511]!).ts).toBe(T0 + 6_000);

    const schedLines = files.get('metrics/runtime_sched.jsonl')!.toString('utf8').trimEnd().split('\n');
    expect(schedLines).toHaveLength(512);
    expect(JSON.parse(schedLines[0]!).ts).toBe(T0 - 5_000);
    expect(JSON.parse(schedLines[511]!).ts).toBe(T0 + 6_000);

    // 2. Omissions recorded in manifest.json
    const manifest = JSON.parse(files.get('manifest.json')!.toString('utf8')) as {
      omissions: Array<{ path: string; reason: string; limit?: number }>;
    };
    expect(manifest.omissions).toContainEqual(
      expect.objectContaining({ path: 'metrics/runtime_governor.jsonl', reason: 'row_limit', limit: 512 }),
    );
    expect(manifest.omissions).toContainEqual(
      expect.objectContaining({ path: 'metrics/runtime_sched.jsonl', reason: 'row_limit', limit: 512 }),
    );

    // 3. Exact baseline-to-latest deltas computed despite middle-row truncation!
    const setup = JSON.parse(files.get('setup.json')!.toString('utf8')) as {
      engine: { runtime: { sched: Array<{ delta: { globalSteps: number; preemptions: number; replans: number } }> } };
    };
    expect(setup.engine.runtime.sched[0]!.delta).toMatchObject({
      globalSteps: 600,
      preemptions: 5,
      replans: 15,
    });

    const perfSummary = JSON.parse(files.get('metrics/perf_summary.json')!.toString('utf8')) as {
      rollup: {
        schedulerAndGovernor: {
          preemptions: number;
          replans: number;
          resourceSuspensions: number;
          metalOutOfMemory: number;
          publicationsRefused: number;
          deniedReservations: number;
        };
      };
    };
    expect(perfSummary.rollup.schedulerAndGovernor).toMatchObject({
      preemptions: 5,
      replans: 15,
      resourceSuspensions: 2,
      metalOutOfMemory: 1,
      publicationsRefused: 3,
      deniedReservations: 4,
    });
  });

  it('uses safe archive workflow filenames and redacts omission paths in both manifest.json and README.md', async () => {
    const rt = start(false);
    const agentHome = join(home, '.mlx-agent');
    const cwd = join(home, 'work', 'proj');
    const dir = sessionDir(agentHome, cwd, WORK_ID);
    const extraNeedle = 'ProjectAurora';
    const normalRunId = `run-1 ${extraNeedle} ${EXA_KEY}`;
    const oversizedRunId = `run-2 ${extraNeedle} ${EXA_KEY}`;

    write(
      join(dir, 'workflows', normalRunId, 'state.json'),
      JSON.stringify({ status: 'completed', note: `for ${extraNeedle}` }),
    );
    const oversizedPath = join(dir, 'workflows', oversizedRunId, 'state.json');
    write(oversizedPath, '');
    truncateSync(oversizedPath, 64 * 1024 * 1024 + 1);

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['agent'],
      keep: [],
      extra: [{ text: extraNeedle, kind: 'codename' }],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);

    // 1. Safe archive entry names only: normal workflow included as workflow-1.json, oversized omitted as workflow-2.json.
    const entryNames = [...files.keys()];
    expect(entryNames).toContain('agent/workflows/workflow-1.json');
    expect(entryNames).not.toContain('agent/workflows/workflow-2.json');

    // 2. Neither the secret nor the extra needle appears in ANY ZIP entry name, manifest.json, README.md, or file content!
    for (const name of entryNames) {
      expect(name, `entry name leaked needle`).not.toContain(extraNeedle);
      expect(name, `entry name leaked EXA_KEY`).not.toContain(EXA_KEY);
      const text = files.get(name)!.toString('utf8');
      expect(text, `file content leaked needle in ${name}`).not.toContain(extraNeedle);
      expect(text, `file content leaked EXA_KEY in ${name}`).not.toContain(EXA_KEY);
    }

    // 3. Normal workflow preserved runId inside JSON (and redacted it!).
    const wf1 = JSON.parse(files.get('agent/workflows/workflow-1.json')!.toString('utf8')) as {
      runId?: string;
      status: string;
      note?: string;
    };
    expect(wf1.status).toBe('completed');
    expect(wf1.runId).toBeDefined();
    expect(wf1.runId).toContain('[secret_');
    expect(wf1.note).toContain('[codename_');

    // 4. Oversized workflow recorded under its safe archive path in BOTH manifest.json and README.md.
    const manifest = JSON.parse(files.get('manifest.json')!.toString('utf8')) as {
      omissions: Array<{ path: string; reason: string }>;
    };
    expect(manifest.omissions).toContainEqual(
      expect.objectContaining({ path: 'agent/workflows/workflow-2.json', reason: 'file_too_large' }),
    );
    const readmeText = files.get('README.md')!.toString('utf8');
    expect(readmeText).toContain('agent/workflows/workflow-2.json');
  });

  it('excludes child-only live models, lastLoad, gov scheduler entries, and shared-proc gov decisions when subagents is unchecked', async () => {
    const rt = start(false);
    const livePid = process.pid;
    const now = Date.now();
    const procStartedAt = T0 - 20_000;
    const childSecretModel = 'child-secret-model';
    const childDecisionText = 'evicted child-secret-model kv cache for child turn';

    const agentHome = join(home, '.mlx-agent');
    const childCwd = join(agentHome, 'worktrees', 'proj', `subagent-${CHILD_ID}`);
    const childDir = sessionDir(agentHome, childCwd, CHILD_ID);
    write(
      join(childDir, 'summary.json'),
      summary(CHILD_ID, childCwd, {
        session_kind: 'subagent',
        parent_session_id: WORK_ID,
        current_model_id: childSecretModel,
      }),
    );

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      [
        JSON.stringify({
          v: 2,
          traceId: 'trace-root-shared-proc',
          ts: T0 + 1_000,
          pid: livePid,
          model: 'qwen3.5-27b',
          modelId: 'qwen3.5-27b',
          outcome: 'ok',
          finishReason: 'stop',
          durationMs: 1_000,
          promptTokens: 800,
          outputTokens: 40,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 0,
        }),
        JSON.stringify({
          v: 2,
          traceId: 'trace-child-shared-proc',
          ts: T0 + 2_000,
          pid: livePid,
          model: childSecretModel,
          modelId: childSecretModel,
          outcome: 'ok',
          finishReason: 'stop',
          durationMs: 1_000,
          promptTokens: 600,
          outputTokens: 30,
          clientSession: CHILD_ID,
          clientCall: 'turn',
          clientTurn: 0,
        }),
      ].join('\n') + '\n',
    );

    const govSchedEntry = (model: string, modelId: number) => ({
      model,
      modelId,
      queued: 0,
      waitingResources: 0,
      waitingPrefix: 0,
      prefilling: 0,
      decoding: 1,
      prefillBatches: 1,
      prefillRows: 1,
      decodeBatches: 10,
      prefillUnits: 1,
      boundCuts: 0,
      replans: 0,
      decodeGapTargetMs: 50,
      decodeBatchesByWidth: { '1': 10 },
      contendedPrefillMs: { p50: 0, p95: 0, p99: 0, max: 0, total: 0, samples: 0 },
    });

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
          version: '0.0.31',
        }),
        JSON.stringify({
          v: 1,
          k: 'gov',
          ts: T0 - 2_000,
          pid: livePid,
          startedAt: procStartedAt,
          pressure: 'normal',
          hostPressure: 'normal',
          growthAllowed: true,
          limitBytes: 20_000_000_000,
          chargedBytes: 10_000_000_000,
          headroomBytes: 10_000_000_000,
          replans: 0,
          resourceSuspensions: 0,
          resourceResumptions: 0,
          resourceTimeouts: 0,
          capacityExhausted: 0,
          metalOutOfMemory: 0,
          publicationsRefused: 0,
          deniedReservations: 0,
          scheduler: [govSchedEntry('qwen3.5-27b', 1), govSchedEntry(childSecretModel, 2)],
          decisions: [childDecisionText],
        }),
        JSON.stringify({
          v: 1,
          k: 'gov',
          ts: T0 + 2_500,
          pid: livePid,
          startedAt: procStartedAt,
          pressure: 'normal',
          hostPressure: 'normal',
          growthAllowed: true,
          limitBytes: 20_000_000_000,
          chargedBytes: 12_000_000_000,
          headroomBytes: 8_000_000_000,
          replans: 0,
          resourceSuspensions: 0,
          resourceResumptions: 0,
          resourceTimeouts: 0,
          capacityExhausted: 0,
          metalOutOfMemory: 0,
          publicationsRefused: 0,
          deniedReservations: 0,
          scheduler: [govSchedEntry('qwen3.5-27b', 1), govSchedEntry(childSecretModel, 2)],
          decisions: [childDecisionText],
        }),
      ].join('\n') + '\n',
    );

    write(
      join(base, 'runtime', `live-${livePid}.json`),
      JSON.stringify({
        v: 3,
        pid: livePid,
        startedAt: procStartedAt,
        ts: now,
        intervalMs: 1000,
        host: 'desktop',
        version: '0.0.31',
        port: 54321,
        formFactor: 'desktop',
        persistPagedCache: true,
        coldCapture: null,
        health: 'ok',
        mem: { active: 10_000, peak: 12_000, cache: 1_000, wiredLimit: 100_000, rss: 15_000 },
        governor: null,
        work: { ms: { loading: 0, waiting: 0, prepare: 0, prefill: 0, decode: 0, running: 0 } },
        loading: [{ model: childSecretModel, startedAt: now - 100, phase: 'weights', stepsDone: 1, steps: 2 }],
        unhealthyModels: [{ name: childSecretModel, reason: 'child model failed' }],
        lastLoad: { label: childSecretModel, startedAt: now - 500, finishedAt: now - 100, ok: true },
        rates: { windowMs: 10_000, outputTps: 50, prefillTps: 1000 },
        counters: { ok: 2, error: 0, cancelled: 0, outputTokens: 70, loads: 2, rejected: 0 },
        models: [
          {
            name: 'qwen3.5-27b',
            modelType: 'qwen3_5',
            ctxWindow: 131072,
            paged: true,
            maxConcurrent: 4,
            loadedAt: procStartedAt,
            loadMs: 1000,
            inFlight: 0,
            queued: 0,
            queueLimit: 8,
            pool: null,
            experts: null,
            images: false,
          },
          {
            name: childSecretModel,
            modelType: 'qwen3_5',
            ctxWindow: 32768,
            paged: true,
            maxConcurrent: 2,
            loadedAt: procStartedAt + 1000,
            loadMs: 800,
            inFlight: 0,
            queued: 0,
            queueLimit: 4,
            pool: null,
            experts: null,
            images: false,
          },
        ],
        turns: [],
      }),
    );

    const body = await scan(rt);
    const rootOnlySave = await save(rt, {
      snapshot: body.snapshot,
      contents: ['metrics', 'setup'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!rootOnlySave.ok) throw new Error(rootOnlySave.code);
    const rootFiles = zipOf(rootOnlySave.body.path);

    // Neither childSecretModel nor childDecisionText may appear ANYWHERE in the root-only archive!
    for (const [name, data] of rootFiles) {
      const text = data.toString('utf8');
      expect(text, `leaked ${childSecretModel} in ${name}`).not.toContain(childSecretModel);
      expect(text, `leaked child decision text in ${name}`).not.toContain(childDecisionText);
    }

    const rootSetup = JSON.parse(rootFiles.get('setup.json')!.toString('utf8')) as {
      engine: {
        processes: Array<{
          models: Array<{ name: string }>;
          loading?: Array<{ model: string }>;
          unhealthyModels?: Array<{ name: string }>;
          lastLoad?: { label: string };
        }>;
      };
    };
    expect(rootSetup.engine.processes[0]!.models.map((m) => m.name)).toEqual(['qwen3.5-27b']);
    expect(rootSetup.engine.processes[0]!.loading).toEqual([]);
    expect(rootSetup.engine.processes[0]!.unhealthyModels).toBeUndefined();
    expect(rootSetup.engine.processes[0]!.lastLoad).toBeUndefined();

    const rootGovLines = rootFiles
      .get('metrics/runtime_governor.jsonl')!
      .toString('utf8')
      .trimEnd()
      .split('\n')
      .map((l) => JSON.parse(l) as { scheduler?: Array<{ model?: string }>; decisions?: string[] });
    expect(rootGovLines).toHaveLength(2);
    for (const row of rootGovLines) {
      expect(row.scheduler?.map((s) => s.model)).toEqual(['qwen3.5-27b']);
      expect(row.decisions).toBeUndefined();
    }

    // Saving the same snapshot WITH subagents retains the child live model, lastLoad, gov scheduler, and decisions!
    const withSubSave = await save(rt, {
      snapshot: body.snapshot,
      contents: ['metrics', 'setup', 'subagents'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!withSubSave.ok) throw new Error(withSubSave.code);
    const withSubFiles = zipOf(withSubSave.body.path);
    expect(withSubFiles.get('setup.json')!.toString('utf8')).toContain(childSecretModel);
    expect(withSubFiles.get('metrics/runtime_governor.jsonl')!.toString('utf8')).toContain(childDecisionText);
  });

  it('caps runtime_samples at 4,000 while reserving baseline + latest endpoint for every attributed process', async () => {
    const rt = start(false);
    const pidA = 41001;
    const pidB = 41002;
    const startA = T0 - 10_000;
    const startB = T0 + 10_000;

    write(
      join(base, 'traces', '2027-01-15-1.jsonl'),
      [
        JSON.stringify({
          v: 2,
          traceId: 'tr-proc-a',
          ts: T0 + 5_000,
          pid: pidA,
          model: 'qwen3.5-27b',
          outcome: 'ok',
          finishReason: 'stop',
          durationMs: 5_000, // [T0, T0 + 5_000]
          promptTokens: 500,
          outputTokens: 50,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 0,
        }),
        JSON.stringify({
          v: 2,
          traceId: 'tr-proc-b',
          ts: T0 + 16_000,
          pid: pidB,
          model: 'qwen3.5-27b',
          outcome: 'ok',
          finishReason: 'stop',
          durationMs: 5_000, // [T0 + 11_000, T0 + 16_000]
          promptTokens: 500,
          outputTokens: 50,
          clientSession: WORK_ID,
          clientCall: 'turn',
          clientTurn: 1,
        }),
      ].join('\n') + '\n',
    );

    const linesA: string[] = [
      JSON.stringify({ v: 1, k: 'proc', ts: startA, pid: pidA, startedAt: startA, host: 'desktop', version: '0.0.31' }),
      // Baseline sample for proc A (ts <= T0)
      JSON.stringify({
        v: 1,
        k: 'sample',
        ts: T0 - 1_000,
        pid: pidA,
        startedAt: startA,
        busy: true,
        health: 'ok',
        swapUsed: 100_000_000,
        diskReadBytes: 1_000_000,
      }),
    ];
    // 4,100 in-window samples for proc A, with a big late jump ONLY on the very last row!
    for (let i = 1; i <= 4_100; i++) {
      const isLast = i === 4_100;
      linesA.push(
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: T0 + i,
          pid: pidA,
          startedAt: startA,
          busy: true,
          health: 'ok',
          swapUsed: isLast ? 500_000_000 : 100_000_000,
          diskReadBytes: isLast ? 99_000_000 : 1_000_000,
        }),
      );
    }
    linesA.push(JSON.stringify({ v: 1, k: 'exit', ts: T0 + 9_000, pid: pidA, startedAt: startA, uptimeMs: 19_000 }));
    write(join(base, 'runtime', `2027-01-15-${pidA}.jsonl`), `${linesA.join('\n')}\n`);

    const linesB: string[] = [
      JSON.stringify({ v: 1, k: 'proc', ts: startB, pid: pidB, startedAt: startB, host: 'desktop', version: '0.0.31' }),
      // Baseline + interior + final sample for proc B
      JSON.stringify({
        v: 1,
        k: 'sample',
        ts: T0 + 10_500,
        pid: pidB,
        startedAt: startB,
        busy: true,
        health: 'ok',
        swapUsed: 200_000_000,
        diskReadBytes: 2_000_000,
      }),
      JSON.stringify({
        v: 1,
        k: 'sample',
        ts: T0 + 13_000,
        pid: pidB,
        startedAt: startB,
        busy: true,
        health: 'ok',
        swapUsed: 210_000_000,
        diskReadBytes: 3_000_000,
      }),
      JSON.stringify({
        v: 1,
        k: 'sample',
        ts: T0 + 16_500,
        pid: pidB,
        startedAt: startB,
        busy: true,
        health: 'ok',
        swapUsed: 300_000_000,
        diskReadBytes: 12_000_000,
      }),
    ];
    write(join(base, 'runtime', `2027-01-15-${pidB}.jsonl`), `${linesB.join('\n')}\n`);

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['metrics', 'setup'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);

    const sampleRows = files
      .get('metrics/runtime_samples.jsonl')!
      .toString('utf8')
      .trimEnd()
      .split('\n')
      .map((l) => JSON.parse(l) as { proc_key: string; ts: number; swap_used: number; disk_read_bytes: number });
    expect(sampleRows.length).toBeLessThanOrEqual(4_000);

    const procAKey = `${startA}-${pidA}`;
    const procBKey = `${startB}-${pidB}`;
    const rowsA = sampleRows.filter((r) => r.proc_key === procAKey);
    const rowsB = sampleRows.filter((r) => r.proc_key === procBKey);

    // Proc A retains baseline (T0 - 1_000) AND final jump (T0 + 4_100, swap 500M, disk 99M)!
    expect(rowsA[0]!.ts).toBe(T0 - 1_000);
    expect(rowsA[rowsA.length - 1]!).toMatchObject({
      ts: T0 + 4_100,
      swap_used: 500_000_000,
      disk_read_bytes: 99_000_000,
    });

    // Proc B retains baseline (T0 + 10_500), interior, AND final (T0 + 16_500)!
    expect(rowsB.map((r) => r.ts)).toEqual([T0 + 10_500, T0 + 13_000, T0 + 16_500]);

    // Omission recorded in manifest.json.
    const manifest = JSON.parse(files.get('manifest.json')!.toString('utf8')) as {
      omissions: Array<{ path: string; reason: string; limit?: number }>;
    };
    expect(manifest.omissions).toContainEqual(
      expect.objectContaining({ path: 'metrics/runtime_samples.jsonl', reason: 'row_limit', limit: 4_000 }),
    );

    // Perf summary sees BOTH proc A's late jump (+400M swap, +98M disk) AND proc B's delta (+100M swap, +10M disk)!
    const perfSummary = JSON.parse(files.get('metrics/perf_summary.json')!.toString('utf8')) as {
      rollup: { memory: { swapDeltaBytes: number; diskReadBytesDelta: number } };
    };
    expect(perfSummary.rollup.memory.swapDeltaBytes).toBe(500_000_000);
    expect(perfSummary.rollup.memory.diskReadBytesDelta).toBe(108_000_000);
  });

  it('exports engine/native_errors.log from traceDir using live supervisor generation without MLX_NATIVE_ERROR_FILE', async () => {
    const desktopTraceDir = join(base, 'desktop-traces');
    const rt = start(false, {
      traceDir: desktopTraceDir,
      baseEnv: { HOME: home, PATH: '/usr/bin:/bin' },
    });
    const now = Date.now();
    write(
      join(base, 'supervisor.json'),
      JSON.stringify({
        version: 1,
        mainPid: process.pid,
        writtenAt: now,
        state: 'running',
        pid: process.pid,
        generation: 3,
        streak: 0,
        shortLivedFailures: 0,
        lastExit: null,
        healthStatus: 'ok',
        nativeErrorCount: 1,
        nativeErrorsCapped: false,
        lastNativeErrorContext: null,
        lastNativeErrorAt: null,
        failureReason: null,
      }),
    );
    write(
      join(desktopTraceDir, 'inference-3.native-errors.log'),
      `gen-3 native error at ${home}/weights.bin key=${EXA_KEY}\n`,
    );
    // Also create a stale gen-2 log to verify generation 3 is picked!
    write(join(desktopTraceDir, 'inference-2.native-errors.log'), 'stale gen-2 log\n');

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['setup'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    const nativeLog = files.get('engine/native_errors.log')?.toString('utf8');
    expect(nativeLog).toBeDefined();
    expect(nativeLog).toContain('gen-3 native error at ~/weights.bin');
    expect(nativeLog).toContain('[secret_');
    expect(nativeLog).not.toContain(EXA_KEY);
    expect(nativeLog).not.toContain('stale gen-2 log');
  });

  it('exports proc gitSha/envFlags, sample host/thermal fields, and joins runtime procs directly via proc_key and start_ts', async () => {
    const rt = start(false);
    const sharedPid = 55_555;
    // Two processes share the SAME PID (PID reuse). Both have NULL exit_ts and overlapping
    // crash slack so a pure PID+timestamp heuristic would pick the newer process (startedAt DESC).
    // The trace carries `procKey` pointing explicitly at the OLDER process (`oldKey`) plus a
    // `startTs` earlier than `ts - durationMs` (preflight outside durationMs).
    const oldStart = T0 - 300_000;
    const newStart = T0 - 150_000;
    const oldKey = `${oldStart}-${sharedPid}`;
    const newKey = `${newStart}-${sharedPid}`;
    const gitSha = 'a1b2c3d4e5f60718293a4b5c6d7e8f9012345678';

    write(
      join(base, 'runtime', `2027-01-15-${sharedPid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: oldStart,
          pid: sharedPid,
          startedAt: oldStart,
          host: 'desktop',
          version: '0.0.35',
          chip: 'Apple M4 Max',
          gitSha,
          envFlags: {
            MLX_QWEN4_KV_FORMAT: 'INT8',
            MLX_QWEN4_MAX_LANES: 8,
            MLX_QWEN4_PAGED: true,
            MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
            // Unlisted keys & opaque filenames must be dropped at ingest and export:
            MLX_UNLISTED_SECRET: 'foo',
            MLX_CUSTOM_FLAG: true,
            MLX_QWEN4_PREFILL_CHUNK: 'review-marker.txt',
            MLX_QWEN4_TREE: 'review-marker.txt',
            HOME: '/Users/should-not-leak',
          },
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: T0 - 70_000,
          pid: sharedPid,
          startedAt: oldStart,
          busy: true,
          hostAvailableBytes: 50_000_000_000,
          hostWiredBytes: 20_000_000_000,
          hostCompressorBytes: 2_000_000_000,
          thermalState: 'fair',
          lowPowerMode: true,
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: T0 + 1_000,
          pid: sharedPid,
          startedAt: oldStart,
          busy: false,
          hostAvailableBytes: 48_000_000_000,
          hostWiredBytes: 22_000_000_000,
          hostCompressorBytes: 2_500_000_000,
          thermalState: 'nominal',
          lowPowerMode: false,
        }),
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: newStart,
          pid: sharedPid,
          startedAt: newStart,
          host: 'desktop',
          version: '0.0.36',
          chip: 'Apple M4 Max',
          gitSha: 'deadbeef01234567',
          envFlags: { MLX_QWEN4_SSD_KV: true },
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: T0 + 2_000,
          pid: sharedPid,
          startedAt: newStart,
          busy: false,
        }),
      ].join('\n') + '\n',
    );
    write(
      join(base, 'traces', `2027-01-15-${sharedPid}.jsonl`),
      `${JSON.stringify({
        v: 2,
        traceId: 'trace-direct-proc-key',
        procKey: oldKey,
        pid: sharedPid,
        // `startTs` is 15s before `ts`, while `durationMs` is only 1s: widens window to pull T0 - 70_000 sample!
        startTs: T0 - 15_000,
        firstTokenTs: T0 - 14_500,
        ts: T0,
        durationMs: 1_000,
        model: 'qwen3.5-27b',
        modelId: 'qwen3.5-27b',
        outcome: 'ok',
        finishReason: 'stop',
        promptTokens: 800,
        cachedTokens: 600,
        outputTokens: 50,
        prefixMatchSource: 'warm_live',
        prefixPromptDiverged: 'none',
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['setup', 'metrics', 'trace'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    const setupRaw = files.get('setup.json')!.toString('utf8');
    expect(setupRaw).not.toContain('review-marker.txt');
    expect(setupRaw).not.toContain('MLX_UNLISTED_SECRET');
    expect(setupRaw).not.toContain('MLX_CUSTOM_FLAG');
    expect(setupRaw).not.toContain('should-not-leak');
    const setup = JSON.parse(setupRaw) as {
      engine: {
        runtime: {
          procs: Array<{
            procKey: string;
            gitSha: string | null;
            envFlags: Record<string, string | number | boolean> | null;
          }>;
        };
      };
    };
    // Direct `proc_key` lookup selects ONLY `oldKey`, never `newKey` despite newer startedAt and same PID!
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).toEqual([oldKey]);
    expect(setup.engine.runtime.procs[0]).toMatchObject({
      procKey: oldKey,
      gitSha,
      envFlags: {
        MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
        MLX_QWEN4_KV_FORMAT: 'int8',
        MLX_QWEN4_MAX_LANES: 8,
        MLX_QWEN4_PAGED: true,
      },
    });
    expect(setup.engine.runtime.procs[0]?.procKey).not.toBe(newKey);

    const sampleRows = files
      .get('metrics/runtime_samples.jsonl')!
      .toString('utf8')
      .trimEnd()
      .split('\n')
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(sampleRows.map((r) => r.ts)).toEqual([T0 - 70_000, T0 + 1_000]);
    expect(sampleRows[0]).toMatchObject({
      proc_key: oldKey,
      host_available_bytes: 50_000_000_000,
      host_wired_bytes: 20_000_000_000,
      host_compressor_bytes: 2_000_000_000,
      thermal_state: 'fair',
      low_power_mode: 1,
    });
    expect(sampleRows[1]).toMatchObject({
      proc_key: oldKey,
      thermal_state: 'nominal',
      low_power_mode: 0,
    });
  });

  it('strips unlisted keys and opaque strings from tampered SQLite env_flags_json rows during export', () => {
    const { agentHome, chatRoot } = seed();
    const db = openDashboardDb(':memory:');
    try {
      const insertProc = db.sqlite.prepare(
        `INSERT INTO runtime_procs (proc_key, pid, started_at, host, version, env_flags_json, first_ts, last_ts)
         VALUES (?, ?, ?, 'desktop', '0.0.35', ?, ?, ?)`,
      );
      const mixedKey = `${T0 - 3000}-7001`;
      const badOnlyKey = `${T0 - 2000}-7002`;
      const validKey = `${T0 - 1000}-7003`;
      insertProc.run(
        mixedKey,
        7001,
        T0 - 3000,
        JSON.stringify({
          MLX_UNLISTED_SECRET: 'foo',
          MLX_CUSTOM_FLAG: true,
          MLX_QWEN4_MAX_LANES: 'review-marker.txt',
          MLX_QWEN4_PAGED: 'review-marker.txt',
          MLX_QWEN4_KV_FORMAT: 'review-marker.txt',
          MLX_QWEN4_PREFILL_CHUNK: 2048,
          MLX_QWEN4_TREE: true,
          MLX_MTP_ADAPTIVE_DEPTH_MODE: 'EV',
        }),
        T0 - 3000,
        T0,
      );
      insertProc.run(
        badOnlyKey,
        7002,
        T0 - 2000,
        JSON.stringify({
          MLX_UNLISTED_SECRET: 'foo',
          MLX_CUSTOM_FLAG: true,
          MLX_QWEN4_MAX_LANES: 'review-marker.txt',
          MLX_QWEN4_PAGED: 'review-marker.txt',
          MLX_QWEN4_KV_FORMAT: 'review-marker.txt',
        }),
        T0 - 2000,
        T0,
      );
      insertProc.run(
        validKey,
        7003,
        T0 - 1000,
        JSON.stringify({
          MLX_QWEN4_MAX_LANES: 8,
          MLX_QWEN4_PAGED: true,
          MLX_QWEN4_KV_FORMAT: 'INT8',
          MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
        }),
        T0 - 1000,
        T0,
      );

      const agentSessions = new AgentSessionsReader({ agentHome });
      const chatSessions = new AgentSessionsReader({ agentHome: join(chatRoot, 'chat-agent'), origin: 'chat' });
      const snap = takeSnapshot({ agentSessions, chatSessions, dash: db, workIds: new Set([WORK_ID]) }, WORK_ID, {
        needles: [],
        keysComplete: true,
        names: { home, user: USER, host: HOST },
        setup: {
          portato: '0.0.35',
          platform: 'darwin',
          release: '25.0.0',
          arch: 'arm64',
          chip: 'Apple M4 Max',
          memoryBytes: 64 * 1024 ** 3,
          agent: null,
          models: [],
        },
        engine: null,
      })!;
      const setupRaw = snap.files.find((f) => f.path === 'setup.json')!.raw;
      expect(setupRaw).not.toContain('review-marker.txt');
      expect(setupRaw).not.toContain('MLX_UNLISTED_SECRET');
      expect(setupRaw).not.toContain('MLX_CUSTOM_FLAG');

      const setup = JSON.parse(setupRaw) as {
        engine: {
          runtime: {
            procs: Array<{
              procKey: string;
              envFlags: Record<string, string | number | boolean> | null;
            }>;
          };
        };
      };
      const byKey = new Map(setup.engine.runtime.procs.map((p) => [p.procKey, p.envFlags]));
      expect(byKey.get(mixedKey)).toEqual({
        MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
        MLX_QWEN4_PREFILL_CHUNK: 2048,
        MLX_QWEN4_TREE: true,
      });
      expect(byKey.get(badOnlyKey)).toBeNull();
      expect(byKey.get(validKey)).toEqual({
        MLX_MTP_ADAPTIVE_DEPTH_MODE: 'ev',
        MLX_QWEN4_KV_FORMAT: 'int8',
        MLX_QWEN4_MAX_LANES: 8,
        MLX_QWEN4_PAGED: true,
      });
    } finally {
      db.close();
    }
  });

  it('falls back to pid + lifetime correlation when a trace proc_key misses in runtime_procs', async () => {
    const rt = start(false);
    const sharedPid = 53_210;
    const realStart = T0 - 120_000;
    const realExit = T0 + 5_000;
    const recycledStart = T0 + 20_000;
    const realKey = `${realStart}-${sharedPid}`;
    const unresolvedKey = `${T0 - 10_000}-${sharedPid}`;
    const recycledKey = `${recycledStart}-${sharedPid}`;

    write(
      join(base, 'runtime', `2027-01-15-${sharedPid}.jsonl`),
      [
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: realStart,
          pid: sharedPid,
          startedAt: realStart,
          host: 'embedded',
          version: '0.0.35',
          chip: 'Apple M4 Max',
        }),
        JSON.stringify({
          v: 1,
          k: 'sample',
          ts: T0 - 1_000,
          pid: sharedPid,
          startedAt: realStart,
          busy: true,
          thermalState: 'nominal',
        }),
        JSON.stringify({ v: 1, k: 'exit', ts: realExit, pid: sharedPid, startedAt: realStart }),
        // Recycled PID started after the trace ended: must NOT match.
        JSON.stringify({
          v: 1,
          k: 'proc',
          ts: recycledStart,
          pid: sharedPid,
          startedAt: recycledStart,
          host: 'embedded',
          version: '0.0.35',
          chip: 'Apple M4 Max',
        }),
      ].join('\n') + '\n',
    );
    write(
      join(base, 'traces', `2027-01-15-${sharedPid}.jsonl`),
      `${JSON.stringify({
        v: 2,
        traceId: 'trace-unresolved-proc-key',
        procKey: unresolvedKey,
        pid: sharedPid,
        startTs: T0 - 2_000,
        ts: T0,
        durationMs: 2_000,
        model: 'qwen3.5-27b',
        modelId: 'qwen3.5-27b',
        outcome: 'ok',
        finishReason: 'stop',
        promptTokens: 400,
        outputTokens: 40,
        clientSession: WORK_ID,
        clientCall: 'turn',
        clientTurn: 0,
      })}\n`,
    );

    const body = await scan(rt);
    const result = await save(rt, {
      snapshot: body.snapshot,
      contents: ['setup', 'metrics'],
      keep: [],
      extra: [],
      check: null,
    });
    if (!result.ok) throw new Error(result.code);
    const files = zipOf(result.body.path);
    const setup = JSON.parse(files.get('setup.json')!.toString('utf8')) as {
      engine: {
        runtime: {
          procs: Array<{ procKey: string }>;
        };
      };
    };
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).toEqual([realKey]);
    expect(setup.engine.runtime.procs.map((p) => p.procKey)).not.toContain(recycledKey);

    const sampleRows = files
      .get('metrics/runtime_samples.jsonl')!
      .toString('utf8')
      .trimEnd()
      .split('\n')
      .map((l) => JSON.parse(l) as Record<string, unknown>);
    expect(sampleRows).toHaveLength(1);
    expect(sampleRows[0]).toMatchObject({ proc_key: realKey, ts: T0 - 1_000 });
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
