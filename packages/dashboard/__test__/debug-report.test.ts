/**
 * Settings > Data > Copy debug report (`GET /api/app/debug-report`): a seeded fake home with a fake secret in every
 * place the app knows of, and the report built from it through the runtime.
 */

import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { fixturePaths, writeLiveFile } from '../scripts/dev-fixture.js';
import type { ApiRequest, MainApiContext } from '../src/api/context.js';
import { routeThreadFor } from '../src/api/dispatch.js';
import { ApiError } from '../src/api/errors.js';
import { handleDebugReport } from '../src/api/handlers/debug-report.js';
import type { InferenceEndpoint } from '../src/chat/agent/endpoint.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import {
  buildDebugReport,
  cutPaths,
  cutSecrets,
  DEBUG_REPORT_MAX_BYTES,
  DEBUG_SECTION_MAX_BYTES,
  mcpServerNames,
  parseDottedKey,
  replaceWord,
  reportText,
  scrubOf,
  scrubText,
  type DebugReportSources,
  type DebugSystem,
} from '../src/debug-report.js';
import type { RuntimeLive } from '../src/live.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import { fakeGh, TOKEN as GH_TOKEN } from './helpers/fake-gh.js';

const USER = 'canaryuser';
const HOST = 'canary-host.local';
const INFERENCE_TOKEN = 'inference-token-LEAKCANARY-0123456789abcdef';
const EXA_KEY = 'exa-key-LEAKCANARY-0123456789abcdef';
const BRAVE_KEY = 'brave-key-LEAKCANARY-0123456789abcdef';
const MCP_SECRET = 'mcp-header-LEAKCANARY-0123456789';
const ENV_SECRET = 'env-var-LEAKCANARY-0123456789';
const CONVERSATION = 'conversation-text-LEAKCANARY';
const PROMPT = 'prompt-text-LEAKCANARY';
const MODEL = 'Qwen3.5-27B-4bit';

let base: string;
let home: string;
let runtime: DashboardRuntime | undefined;

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'dash-debug-report-'));
  home = join(base, USER);
  mkdirSync(home, { recursive: true });
});

afterEach(async () => {
  await runtime?.close();
  runtime = undefined;
  rmSync(base, { recursive: true, force: true });
});

function write(path: string, text: string): void {
  mkdirSync(join(path, '..'), { recursive: true });
  writeFileSync(path, text);
}

function system(): Partial<DebugSystem> {
  return { home, user: USER, host: HOST, chip: 'Apple M5 Max', memBytes: 128 * 1024 ** 3 };
}

/** Every place a secret or private text lives in a real home, seeded with a canary. */
function seedHome(now: number): { endpoint: InferenceEndpoint; secrets: MemorySecretStore } {
  const paths = fixturePaths(home);
  const chatRoot = join(home, '.mlx-node', 'chat');
  write(join(chatRoot, 'conversations.json'), JSON.stringify({ version: 1, items: [{ title: CONVERSATION }] }));
  write(
    join(chatRoot, 'chat-agent', 'sessions', 's1', 'messages.jsonl'),
    `${JSON.stringify({ text: CONVERSATION })}\n`,
  );
  write(join(paths.agentHome, 'sessions', 's2', 'messages.jsonl'), `${JSON.stringify({ text: CONVERSATION })}\n`);
  write(
    join(paths.agentHome, 'config.toml'),
    [
      '[mcp_servers.github]',
      'command = "gh-mcp"',
      `headers = { Authorization = "Bearer ${MCP_SECRET}" }`,
      '[mcp_servers."linear tools".env]',
      `LINEAR_KEY = "${MCP_SECRET}"`,
      '[mcp_servers]',
      `figma = { url = "https://mcp.example/${MCP_SECRET}" }`,
    ].join('\n'),
  );
  const log = (lvl: string, msg: string): string =>
    JSON.stringify({
      ts: '2026-12-03T10:00:00.000Z',
      src: 'shell',
      pid: 1,
      ver: '0.4.0',
      lvl,
      sid: 's2',
      msg,
      ctx: { prompt: PROMPT },
    });
  write(
    join(paths.agentHome, 'logs', 'unified.jsonl'),
    [
      log('info', `started with ${EXA_KEY}`),
      log('error', `request failed with key ${EXA_KEY} and token ${INFERENCE_TOKEN}`),
      log('warn', `could not read ${join(home, 'project', 'secret.txt')} for ${USER}`),
      log('error', `GET http://127.0.0.1:52114/v1?token=${INFERENCE_TOKEN} failed on ${HOST}`),
    ].join('\n') + '\n',
  );
  write(join(chatRoot, 'chat-agent', 'logs', 'unified.jsonl'), `${log('error', 'chat agent fell over')}\n`);
  write(
    join(paths.tracesDir, '2026-12-03-1.jsonl'),
    [
      JSON.stringify({ traceId: 't1', ts: now - 5000, model: MODEL, outcome: 'ok', finishReason: 'stop' }),
      JSON.stringify({
        traceId: 't2',
        ts: now - 1000,
        model: MODEL,
        outcome: 'error',
        errorKind: 'exception',
        failPhase: 'prefill',
        endpoint: 'messages',
        dispatch: 'start',
        finishReason: 'error',
        durationMs: 1234.5,
        promptTokens: 9000,
        ctxWindow: 262144,
        prompt: PROMPT,
        coldRoot: join(home, '.cache'),
      }),
    ].join('\n') + '\n',
  );
  write(
    paths.supervisorPath,
    JSON.stringify({
      version: 1,
      mainPid: process.pid,
      state: 'restarting',
      pid: 123,
      generation: 4,
      streak: 2,
      shortLivedFailures: 1,
      lastExit: { verdict: 'crash', code: null, signal: 'SIGSEGV', atMs: now - 2000 },
      healthStatus: 'error',
      nativeErrorCount: 3,
      nativeErrorsCapped: false,
      lastNativeErrorContext: `metal failed for ${USER} at ${join(home, 'models')}`,
      lastNativeErrorAt: now - 2500,
      failureReason: `start failed: token ${INFERENCE_TOKEN} on ${HOST}`,
      writtenAt: now,
    }),
  );
  writeLiveFile(home, { pid: process.pid, startedAt: now - 60_000 }, now);
  write(join(paths.modelsDir, MODEL, 'config.json'), '{}');
  const secrets = new MemorySecretStore();
  void secrets.set('exa', EXA_KEY);
  void secrets.set('brave', BRAVE_KEY);
  const endpoint: InferenceEndpoint = {
    version: 1,
    pid: process.pid,
    url: 'http://127.0.0.1:52114',
    token: INFERENCE_TOKEN,
    models: [
      {
        name: MODEL,
        path: join(paths.modelsDir, MODEL),
        base: 'Qwen3.5-27B',
        variant: '4bit',
        format: 'mlx',
        modelType: 'qwen3_5',
        kind: 'chat',
      },
    ],
  };
  return { endpoint, secrets };
}

function start(endpoint: InferenceEndpoint, secrets: MemorySecretStore): DashboardRuntime {
  const paths = fixturePaths(home);
  process.env.MLX_DEBUG_REPORT_CANARY = ENV_SECRET;
  runtime = createDashboardRuntime({
    ...paths,
    dbPath: ':memory:',
    inProcessWorker: true,
    chat: {
      tempRoots: [],
      root: join(home, '.mlx-node', 'chat'),
      homeDir: home,
      baseEnv: { HOME: home, PATH: '/usr/bin:/bin', MLX_DEBUG_REPORT_CANARY: ENV_SECRET },
      readEndpoint: async () => endpoint,
      secrets,
      modelSize: async () => 15 * 1024 ** 3,
    },
    systemOneHistoryPath: join(home, 'systemone.json'),
    github: fakeGh({}).deps,
    whatsNew: { version: '0.0.28' },
    debugSystem: system(),
  });
  return runtime;
}

async function report(rt: DashboardRuntime, query = ''): Promise<string> {
  const response = await rt.call({ method: 'GET', path: `/api/app/debug-report${query}` });
  expect(response.ok).toBe(true);
  if (!response.ok) throw new Error(response.message);
  const body = response.body as { text: unknown };
  expect(Object.keys(body)).toEqual(['text']);
  expect(typeof body.text).toBe('string');
  return body.text as string;
}

describe('debug report route', () => {
  it('lives on the transport thread', () => {
    expect(routeThreadFor('GET', '/api/app/debug-report')).toBe('main');
  });

  it('holds the allowlist and no secret, conversation, prompt, home, user or host name', async () => {
    const now = Date.now();
    const { endpoint, secrets } = seedHome(now);
    try {
      const text = await report(start(endpoint, secrets), `?model=${encodeURIComponent(MODEL)}`);

      for (const secret of [
        INFERENCE_TOKEN,
        EXA_KEY,
        BRAVE_KEY,
        MCP_SECRET,
        ENV_SECRET,
        GH_TOKEN,
        CONVERSATION,
        PROMPT,
      ]) {
        expect(text).not.toContain(secret);
      }
      expect(text).not.toContain(home);
      expect(text).not.toContain(base);
      expect(text.toLowerCase()).not.toContain(USER);
      expect(text.toLowerCase()).not.toContain('canary-host');
      expect(text).not.toContain('52114');

      for (const title of [
        '# Portato debug report',
        '## App',
        '## Computer',
        '## Engine',
        '## Loaded models',
        '## Model for new conversations',
        '## Recent engine errors',
        '## Engine log',
        '## Agent log (Work)',
        '## Agent log (Chat)',
        '## GitHub CLI',
        '## Web search',
        '## MCP servers (Work)',
      ]) {
        expect(text).toContain(title);
      }
      expect(text).toContain('- Portato: 0.0.28');
      expect(text).toContain('- Chip: Apple M5 Max');
      expect(text).toContain('- Memory: 128.0 GiB');
      expect(text).toContain('- Supervisor: restarting, start 4, 2 restarts in a row, 1 short-lived failures');
      expect(text).toContain('- Last native error: metal failed for <user> at <path>');
      expect(text).toContain('- Last start failure: start failed: token [redacted] on <host>');
      expect(text).toContain(`- Name: ${MODEL}`);
      expect(text).toContain('- Format: mlx');
      expect(text).toContain('- Variant: 4bit');
      expect(text).toContain('- Folder: in the models folder');
      expect(text).toContain(
        `model ${MODEL}, kind exception, phase prefill, endpoint messages, dispatch start, reason error, 1235 ms, prompt 9000 tokens, window 262144 tokens`,
      );
      expect(text).toContain('error shell 0.4.0: request failed with key [redacted] and token [redacted]');
      expect(text).toContain('warn shell 0.4.0: could not read <path> for <user>');
      expect(text).toContain('error shell 0.4.0: GET <path> failed on <host>');
      expect(text).not.toContain('started with');
      expect(text).toContain('chat agent fell over');
      expect(text).toContain('- installed, signed in');
      expect(text).toContain('- github\n- linear tools\n- figma\n');
      expect(Buffer.byteLength(text, 'utf8')).toBeLessThan(64 * 1024);
    } finally {
      delete process.env.MLX_DEBUG_REPORT_CANARY;
    }
  });

  it('an empty home: every section says what it lacks; a model the app does not know is not shown', async () => {
    const paths = fixturePaths(home);
    runtime = createDashboardRuntime({
      ...paths,
      dbPath: ':memory:',
      inProcessWorker: true,
      chat: {
        tempRoots: [],
        root: join(home, '.mlx-node', 'chat'),
        homeDir: home,
        readEndpoint: async () => null,
        secrets: new MemorySecretStore(),
      },
      systemOneHistoryPath: join(home, 'systemone.json'),
      github: fakeGh({}, { find: async () => null }).deps,
      debugSystem: system(),
    });
    const text = await report(runtime, '?model=made-up-model');
    expect(text).not.toContain('made-up-model');
    expect(text).toContain('## Model for new conversations\n\nNone.');
    expect(text).toContain('## Recent engine errors\n\nNot available.');
    expect(text).toContain('## Agent log (Work)\n\nNot available.');
    expect(text).toContain('## MCP servers (Work)\n\nNone in the agent config.');
    expect(text).toContain('## Loaded models\n\nNone loaded.');
    expect(text).toContain('- not installed');
  });

  it('names no folder outside the home: a located model and a start failure keep their paths out', async () => {
    const now = Date.now();
    const { endpoint, secrets } = seedHome(now);
    const outside = '/Volumes/Client Acme Models/Qwen weights';
    endpoint.models[0]!.path = outside;
    const sup = fixturePaths(home).supervisorPath;
    const state = JSON.parse(readFileSync(sup, 'utf8')) as Record<string, unknown>;
    write(sup, JSON.stringify({ ...state, failureReason: `model folder ${outside}/config.json is gone` }));
    const text = await report(start(endpoint, secrets), `?model=${encodeURIComponent(MODEL)}`);
    expect(text).not.toContain('Acme');
    expect(text).not.toContain('Volumes');
    expect(text).toContain('- Folder: outside the models folder (located or linked)');
    expect(text).toContain('- Last start failure: model folder <path> is gone');
  });

  it('takes no body', async () => {
    const { endpoint, secrets } = seedHome(Date.now());
    const rt = start(endpoint, secrets);
    const response = await rt.call({ method: 'GET', path: '/api/app/debug-report', body: { x: 1 } });
    expect(response).toMatchObject({ ok: false, code: 'E_BAD_REQUEST' });
  });
});

describe('debug report scrub', () => {
  const scrub = scrubOf(
    {
      platform: 'darwin',
      arch: 'arm64',
      release: '25.2.0',
      chip: null,
      memBytes: 0,
      home: '/Users/bob/',
      user: 'bob',
      host: 'Bobs-Mac.local',
    },
    ['sk-secret-1', 'sk-secret-1-longer'],
  );

  it('replaces needles, then the home, the host and the user as whole words', () => {
    expect(scrubText('/Users/bob/models and bob@Bobs-Mac.local, bobby, BOB, Bobs-Mac', scrub)).toBe(
      '~/models and <user>@<host>, bobby, <user>, <host>',
    );
    expect(scrubText('key sk-secret-1-longer and sk-secret-1', scrub)).toBe('key [redacted] and [redacted]');
  });

  it('skips a user or host name too short to be safe', () => {
    const tiny = scrubOf(
      { platform: 'linux', arch: 'x64', release: '', chip: null, memBytes: 0, home: '/', user: 'a', host: 'h' },
      [],
    );
    expect(tiny.user).toBeNull();
    expect(tiny.host).toEqual([]);
    expect(tiny.homes).toEqual([]);
  });

  it('a Windows home is matched with either separator', () => {
    const win = scrubOf(
      {
        platform: 'win32',
        arch: 'arm64',
        release: '',
        chip: null,
        memBytes: 0,
        home: 'C:\\Users\\bob',
        user: 'bob',
        host: null,
      },
      [],
    );
    expect(scrubText('C:\\Users\\bob\\models and C:/Users/bob/x', win)).toBe('~\\models and ~/x');
  });

  it('replaceWord keeps letters, digits and _ as part of a word', () => {
    expect(replaceWord('user user_1 user-1 (user) user1', 'user', 'X')).toBe('X user_1 X-1 (X) user1');
  });

  it('cutPaths takes a path with spaces as one path', () => {
    expect(cutPaths('read /a/My Secret Dir/x.txt now')).toBe('read <path> now');
    expect(cutPaths('copy /a/b to /c/d ok')).toBe('copy <path> to <path> ok');
    expect(cutPaths('read C:\\Users\\x\\My Dir\\y.txt now')).toBe('read <path> now');
  });

  it('cutSecrets keeps event names, model names and plain words', () => {
    for (const plain of [
      'shell.turn.inference_failed',
      'auth recovery: tool 401, refresh failed',
      'auth: preferred_method=api_key but no API key credentials available',
      'Qwen3-Coder-30B-A3B-Instruct-4bit failed at 262144 tokens',
      'MCP server blocked by managed settings policy',
    ]) {
      expect(cutSecrets(plain)).toBe(plain);
    }
    expect(cutSecrets('Authorization: Bearer abc and token=xyz, "api_key": "k1"')).toBe(
      'Authorization: Bearer [redacted] and token=[redacted], "api_key": [redacted]',
    );
    expect(cutSecrets('sha 0123456789abcdef0123456789abcdef01234567 ok')).toBe('sha [redacted] ok');
  });

  it('cutSecrets checks every field of a word, not only the first', () => {
    expect(cutSecrets('MCP response {"error":"unauthorized","token":"hunter2"}')).toBe(
      'MCP response {"error":"unauthorized","token":[redacted]}',
    );
    expect(cutSecrets('{"auth":{"password":"pw1"},"ok":true}')).toBe('{"auth":{"password":[redacted]},"ok":true}');
    expect(cutSecrets('url query a=1&secret=s3&b=2')).toBe('url query a=1&secret=[redacted]&b=2');
    expect(cutSecrets('{"error": "denied", "token": "hunter2"}')).toBe('{"error": "denied", "token": [redacted]');
    expect(cutSecrets('{"step":"auth","token":')).toBe('{"step":"auth","token":');
    expect(cutSecrets('{"step":"auth","token": hunter2')).toBe('{"step":"auth","token": [redacted]');
  });

  it('cutPaths cuts every word with a slash or a backslash', () => {
    expect(cutPaths('read  ~/a/b failed at C:\\x and https://h/p?token=1 ok')).toBe(
      'read <path> failed at <path> and <path> ok',
    );
  });
});

describe('debug report MCP names', () => {
  it('reads table headers, sub-tables, inline tables and dotted keys, never values', () => {
    const toml = [
      '# [mcp_servers.commented]',
      'model = "x"',
      'mcp_servers.dotted.command = "a"',
      '[mcp_servers.one]',
      'command = "one"',
      '[mcp_servers.one.env]',
      'TOKEN = "secret"',
      "[mcp_servers.'two words']",
      '[ mcp_servers . "three" ]',
      '[mcp_servers]',
      'four = { command = "x" }',
      '[other]',
      'mcp_servers = "not a table"',
    ].join('\n');
    expect(mcpServerNames(toml)).toEqual(['dotted', 'one', 'two words', 'three', 'four']);
  });

  it('parseDottedKey rejects what is not a key', () => {
    expect(parseDottedKey('a."b.c".d')).toEqual(['a', 'b.c', 'd']);
    expect(parseDottedKey('a..b')).toBeNull();
    expect(parseDottedKey('"open')).toBeNull();
    expect(parseDottedKey('')).toBeNull();
  });
});

describe('debug report caps', () => {
  const scrub = scrubOf(
    {
      platform: 'darwin',
      arch: 'arm64',
      release: '',
      chip: null,
      memBytes: 0,
      home: '/Users/bob',
      user: null,
      host: null,
    },
    [],
  );

  it('cuts each section and the whole report', () => {
    const line = `- ${'x'.repeat(200)}`;
    const sections = Array.from({ length: 12 }, (_, i) => ({
      title: `Section ${i}`,
      lines: Array.from({ length: 400 }, () => line),
    }));
    const text = reportText('Made now.', sections, scrub);
    expect(Buffer.byteLength(text, 'utf8')).toBeLessThanOrEqual(DEBUG_REPORT_MAX_BYTES);
    const parts = text.split('## ').slice(1);
    expect(parts.length).toBeGreaterThan(1);
    for (const part of parts)
      expect(Buffer.byteLength(`## ${part}`, 'utf8')).toBeLessThanOrEqual(DEBUG_SECTION_MAX_BYTES + 1);
    expect(text).toContain('more lines cut');
    expect(text).toContain('sections cut to keep the report small.');
  });
});

describe('debug report leaks from free text', () => {
  const HF_TOKEN = 'hf_LeakCanaryQwErTyUiOpAsDfGhJkLzXcVbNm';
  const BEARER = 'LeakCanaryBearerValue0123456789';
  const API_KEY = 'LeakCanaryApiKeyValue98765';
  const JSON_TOKEN = 'LeakCanaryJsonToken55';
  const EMAIL = 'jane.doe@example.com';
  const DB_PASS = 'hunter2LeakCanary';
  const SPACED = 'Secret LeakCanary Project';

  function sources(over: Partial<DebugReportSources> = {}): DebugReportSources {
    return {
      version: '0.0.28',
      system: {
        platform: 'darwin',
        arch: 'arm64',
        release: '25.2.0',
        chip: 'Apple M5 Max',
        memBytes: 64 * 1024 ** 3,
        home,
        user: USER,
        host: HOST,
      },
      modelsDir: join(home, '.mlx-node', 'models'),
      tracesDir: join(home, '.mlx-node', 'metrics', 'traces'),
      workAgentHome: join(home, '.mlx-agent'),
      chatAgentHome: join(home, '.mlx-node', 'chat', 'chat-agent'),
      live: async () => {
        throw new Error('no live');
      },
      chatState: async () => {
        throw new Error('no chat');
      },
      readEndpoint: async () => null,
      needles: async () => [INFERENCE_TOKEN],
      github: async () => 'signed-in',
      waitMs: 3_000,
      ...over,
    };
  }

  function logLine(fields: Record<string, unknown>): string {
    return JSON.stringify({
      ts: '2026-12-03T10:00:00.000Z',
      src: 'shell',
      pid: 1,
      ver: '0.4.0',
      lvl: 'error',
      ...fields,
    });
  }

  it('cuts tokens, keys, emails and credentials the app does not know of from agent log messages', async () => {
    write(
      join(home, '.mlx-agent', 'logs', 'unified.jsonl'),
      [
        logLine({ msg: `git push failed: remote: Invalid token ${GH_TOKEN}` }),
        logLine({ msg: `download failed with ${HF_TOKEN}` }),
        logLine({ msg: `MCP figma said 401 for Authorization: Bearer ${BEARER}` }),
        logLine({ msg: `spawn failed with api_key=${API_KEY} set` }),
        logLine({ msg: `bad answer {"token": "${JSON_TOKEN}"}` }),
        logLine({ msg: `commit failed for ${EMAIL}` }),
        logLine({ msg: `connect to admin:${DB_PASS}@db.internal refused` }),
        logLine({ msg: `could not read ${join(home, 'My Secret LeakCanary Project', 'a.txt')} at all` }),
        logLine({ msg: `could not read C:\\Users\\x\\${SPACED}\\b.txt at all` }),
        logLine({ ts: GH_TOKEN, ver: `ver ${HF_TOKEN}`, msg: 'odd fields' }),
      ].join('\n') + '\n',
    );
    const { text } = await buildDebugReport(sources(), null);
    for (const leak of [GH_TOKEN, HF_TOKEN, BEARER, API_KEY, JSON_TOKEN, EMAIL, DB_PASS, 'LeakCanary']) {
      expect(text).not.toContain(leak);
    }
    expect(text).toContain('could not read <path> at all');
    expect(text).toContain('odd fields');
  });

  it('cuts the same from the supervisor free text and MCP server names', async () => {
    const reason = `start failed: HF token ${HF_TOKEN} rejected for ${EMAIL}`;
    const live = async (): Promise<RuntimeLive> => ({
      now: Date.now(),
      status: 'failed',
      processes: [],
      supervisor: {
        state: 'failed',
        pid: null,
        generation: 1,
        streak: 1,
        shortLivedFailures: 1,
        lastExit: null,
        healthStatus: null,
        nativeErrorCount: 0,
        nativeErrorsCapped: false,
        lastNativeErrorContext: null,
        lastNativeErrorAt: null,
        failureReason: reason,
        writtenAt: Date.now(),
      },
    });
    write(
      join(home, '.mlx-agent', 'config.toml'),
      [
        '[mcp_servers]',
        'shell = { command = "sh" }',
        `[mcp_servers."${GH_TOKEN}"]`,
        '[mcp_servers.multi]',
        'args = ["-c", """',
        '[mcp_servers.LeakCanaryInString]',
        `LeakCanaryKey = "${API_KEY}"`,
        '"""]',
      ].join('\n'),
    );
    const { text } = await buildDebugReport(sources({ live }), null);
    expect(text).toContain('- Last start failure: start failed: HF token [redacted] rejected for <email>');
    expect(text).not.toContain(GH_TOKEN);
    expect(text).not.toContain('LeakCanary');
    expect(text).toContain('- shell\n');
    expect(text).toContain('- multi\n');
  });

  it.skipIf(process.platform === 'win32')('a log or config that is not a file is not opened', async () => {
    const agent = join(home, '.mlx-agent');
    mkdirSync(join(agent, 'logs'), { recursive: true });
    execFileSync('mkfifo', [join(agent, 'logs', 'unified.jsonl')]);
    execFileSync('mkfifo', [join(agent, 'config.toml')]);
    mkdirSync(join(home, '.mlx-node', 'chat', 'chat-agent', 'logs', 'unified.jsonl'), { recursive: true });
    const started = Date.now();
    const { text } = await buildDebugReport(sources(), null);
    expect(Date.now() - started).toBeLessThan(1_500);
    expect(text).toContain('## Agent log (Work)\n\nNot available.');
    expect(text).toContain('## Agent log (Chat)\n\nNot available.');
    expect(text).toContain('## MCP servers (Work)\n\nNot available.');
  });

  it('malformed files never fail the report', async () => {
    write(join(home, '.mlx-agent', 'config.toml'), '\u0000\u0001[[[ = "\n[mcp_servers."open\n= = =\n');
    write(join(home, '.mlx-agent', 'logs', 'unified.jsonl'), '\u0000garbage\n{"lvl":"error"\n[1,2]\nnull\n');
    write(join(home, '.mlx-node', 'metrics', 'traces', 'a.jsonl'), '{"outcome":"error","ts":"x"}\n{{{\n');
    const { text } = await buildDebugReport(sources(), null);
    expect(text).toContain('# Portato debug report');
  });

  it('a failing report answers a fixed message, never the error text', async () => {
    const leak = join(home, 'private', 'file.txt');
    const ctx = { debugReport: async () => Promise.reject(new Error(`ENOENT: ${leak}`)) } as unknown as MainApiContext;
    const request: ApiRequest = {
      method: 'GET',
      path: '/api/app/debug-report',
      query: new URLSearchParams(),
      params: {},
      body: null,
    };
    const failure = await handleDebugReport(ctx, request).then(
      () => null,
      (err: unknown) => err,
    );
    expect(failure).toBeInstanceOf(ApiError);
    expect((failure as ApiError).message).not.toContain(leak);
  });
});
