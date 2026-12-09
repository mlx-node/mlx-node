/**
 * The `mlx_browser` server as the agent runs it (a child process on stdio) asking a real host endpoint
 * (`BrowserService` on a Unix socket in a temp folder) with a fake MAIN: the MCP methods and the server's one-line
 * instructions, 8 tools or 9 with images, a bad request, a screenshot as text then image (never `isError`), no
 * endpoint, a stderr that only ever holds the fixed lines, the env it scrubs, tool calls booked with the host when
 * their frames arrive and run one at a time in frame order, Stop and late cancels of calls still queued here, and the
 * source rule (only `node:` and its own folder).
 */

import { spawn } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync } from 'node:fs';
import { connect, createServer, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test';

import { callSignature } from '../src/chat/browser-host/broker.js';
import { BrowserService } from '../src/chat/browser-host/service.js';
import type { BrowserCall } from '../src/chat/browser/args.js';
import { replyLine } from '../src/chat/browser/broker-wire.js';
import { STDERR_LINES } from '../src/chat/browser/errors.js';
import type {
  AgentTabAnswer,
  AgentTabEvent,
  AgentTabReply,
  AgentTabRequest,
  BrowserControl,
} from '../src/chat/browser/main-wire.js';
import { answerFrame, CallQueue, SERVER_INSTRUCTIONS } from '../src/chat/browser/mcp.js';
import { formatErrorText, parseBrowserResultText } from '../src/chat/browser/result-text.js';
import {
  BrowserTools,
  IMAGE_TOOL_DEFINITIONS,
  PRODUCTION_DEPS,
  readBrowserConfig,
  scrubEnv,
  TEXT_TOOL_DEFINITIONS,
} from '../src/chat/browser/tools.js';

const BROWSER_DIR = fileURLToPath(new URL('../src/chat/browser/', import.meta.url));
const BOOTSTRAP = join(BROWSER_DIR, 'server-ts-bootstrap.ts');
const ROOT = mkdtempSync(join(tmpdir(), 'mlxbs-'));

const PAGE: AgentTabReply = {
  ok: true,
  page: {
    url: 'https://example.com/',
    title: 'Example',
    loading: false,
    newDocument: true,
    urlChanged: true,
    titleChanged: true,
    target: null,
    picked: null,
    pressed: null,
    stayed: false,
    events: [],
  },
  walk: {
    doc: 'aaaaaaaaaaaaaaaa',
    vw: 1280,
    vh: 800,
    modal: null,
    cut: false,
    sections: [],
    items: [
      {
        t: 'c',
        ref: 5,
        role: 'link',
        name: 'More information',
        hint: null,
        states: [],
        value: null,
        options: null,
        more: 0,
        pos: 'v',
        sec: 0,
      },
    ],
  },
  read: null,
  image: null,
};

/** MAIN's answer: `admitted` unless MAIN refused the call before it took the owner. */
function answered(reply: AgentTabReply, admitted = true): Promise<AgentTabAnswer> {
  return Promise.resolve({ reply, admitted, tab: 1 });
}

const ops: AgentTabRequest[] = [];
const control: BrowserControl = {
  call: (_id, request) => {
    ops.push(request);
    if (request.op.kind === 'screenshot') {
      return answered({ ...PAGE, walk: null, image: { data: 'AAECAw==', width: 1280, height: 720 } });
    }
    return answered(PAGE);
  },
  abort: () => {},
  onEvent: (_listener: (event: AgentTabEvent) => void) => () => {},
};
const service = new BrowserService({ dir: join(ROOT, 'browser'), control });
let endpoint = '';
let key = '';

beforeAll(async () => {
  service.attach({
    session: () => ({ conv: 'c1', images: true }),
    allowsOpen: () => true,
    ledgerAdd: () => {},
    holdCap: () => {},
  });
  await service.fresh();
  endpoint = service.endpoint;
  key = service.issueKey('work') ?? '';
});

afterAll(async () => {
  await service.close();
});

function allow(call: BrowserCall, toolCallId: string): void {
  service.grant(key, {
    toolCallId,
    tool: call.tool,
    sig: callSignature(call),
    origin: 'https://example.com',
    tab: 1,
    seen: null,
    owner: 't1',
  });
}

interface Run {
  replies: Array<Record<string, unknown>>;
  stderr: string;
  code: number | null;
}

function run(chunks: string[], env: Record<string, string>): Promise<Run> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [BOOTSTRAP], {
      env: { PATH: process.env.PATH ?? '/usr/bin:/bin', NODE_NO_WARNINGS: '1', ...env },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8').on('data', (d: string) => (stdout += d));
    child.stderr.setEncoding('utf8').on('data', (d: string) => (stderr += d));
    child.on('error', reject);
    child.on('close', (code) => {
      const replies = stdout
        .split('\n')
        .filter((l) => l !== '')
        .map((l) => JSON.parse(l) as Record<string, unknown>);
      resolve({ replies, stderr, code });
    });
    for (const chunk of chunks) child.stdin.write(chunk);
    child.stdin.end();
  });
}

const frame = (value: unknown): string => `${JSON.stringify(value)}\n`;
/** A `tools/call` frame of an agent that names no permission request. */
const callTool = (id: number, name: string, args: unknown): string =>
  frame({ jsonrpc: '2.0', id, method: 'tools/call', params: { name, arguments: args } });
/** A `tools/call` frame as the agent sends it: `_meta["x.ai/toolCallId"]` names the ACP request that allowed it. */
const callFor = (id: number, name: string, args: unknown, toolCallId: string): string =>
  frame({
    jsonrpc: '2.0',
    id,
    method: 'tools/call',
    params: { name, arguments: args, _meta: { 'x.ai/toolCallId': toolCallId } },
  });

interface CallResult {
  content: Array<{ type: string; text?: string; mimeType?: string; data?: string }>;
  isError: boolean;
}

function resultOf(reply: Record<string, unknown> | undefined): CallResult {
  return reply?.result as CallResult;
}

function textOf(reply: Record<string, unknown> | undefined): string {
  const result = resultOf(reply);
  expect(result.isError).toBe(false);
  return result.content[0]!.text!;
}

function byId(out: Run): Map<unknown, Record<string, unknown>> {
  return new Map(out.replies.map((r) => [r.id, r]));
}

describe('mlx_browser over stdio', () => {
  it('answers the MCP methods with its instructions, and lists the screenshot tool only with images', async () => {
    const methods = [
      frame({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } }),
      frame({ jsonrpc: '2.0', method: 'notifications/initialized' }),
      frame({ jsonrpc: '2.0', id: 2, method: 'tools/list' }),
      frame({ jsonrpc: '2.0', id: 3, method: 'resources/list' }),
      frame({ jsonrpc: '2.0', id: 4, method: 'ping' }),
    ];
    const text = await run(methods, {});
    const images = await run(methods, { MLX_BROWSER_IMAGES: '1' });
    for (const out of [text, images]) {
      expect(out.code).toBe(0);
      expect(out.stderr).toBe('');
      const replies = byId(out);
      expect(replies.get(1)!.result).toEqual({
        protocolVersion: '2025-06-18',
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: 'mlx_browser', version: '1' },
        instructions: SERVER_INSTRUCTIONS,
      });
      expect(replies.get(3)!.error).toEqual({ code: -32601, message: 'Method not found' });
      expect(replies.get(4)!.result).toEqual({});
    }
    expect(SERVER_INSTRUCTIONS.length).toBeGreaterThan(400);
    expect(SERVER_INSTRUCTIONS.length).toBeLessThan(600);
    const names = (out: Run): string[] =>
      (byId(out).get(2)!.result as { tools: Array<{ name: string }> }).tools.map((t) => t.name);
    expect(names(text)).toEqual([
      'browser_open',
      'browser_click',
      'browser_type',
      'browser_press',
      'browser_snapshot',
      'browser_read',
      'browser_scroll',
      'browser_back',
    ]);
    expect(names(images)).toEqual([...names(text), 'browser_screenshot']);
    expect(byId(images).get(2)!.result).toEqual({ tools: JSON.parse(JSON.stringify(IMAGE_TOOL_DEFINITIONS)) });
    expect(byId(text).get(2)!.result).toEqual({ tools: JSON.parse(JSON.stringify(TEXT_TOOL_DEFINITIONS)) });
  });

  it('opens, clicks and shoots through the host; a screenshot is text then image, never an error', async () => {
    ops.length = 0;
    const open: BrowserCall = { tool: 'browser_open', url: 'https://example.com/' };
    const click: BrowserCall = { tool: 'browser_click', ref: 'e5' };
    allow(open, 'call_open');
    allow(click, 'call_click');
    allow({ tool: 'browser_screenshot' }, 'call_shot');
    const out = await run(
      [
        callFor(1, 'browser_open', { url: 'example.com' }, 'call_open'),
        callFor(2, 'browser_click', { ref: '@E5' }, 'call_click'),
        callFor(3, 'browser_screenshot', {}, 'call_shot'),
      ],
      { MLX_BROWSER_ENDPOINT: endpoint, MLX_BROWSER_KEY: key, MLX_BROWSER_IMAGES: '1' },
    );
    expect(out.stderr).toBe('');
    const replies = byId(out);
    expect(parseBrowserResultText(textOf(replies.get(1)))).toMatchObject({
      kind: 'page',
      did: 'opened https://example.com/',
      changed: ['new page'],
      lines: ['-- visible --', '[e5] link "More information"'],
    });
    expect(parseBrowserResultText(textOf(replies.get(2)))).toMatchObject({
      kind: 'page',
      did: 'clicked [e5] link "More information"',
    });
    const shot = resultOf(replies.get(3));
    expect(shot.isError).toBe(false);
    expect(shot.content).toEqual([
      { type: 'text', text: shot.content[0]!.text },
      { type: 'image', mimeType: 'image/jpeg', data: 'AAECAw==' },
    ]);
    expect(parseBrowserResultText(shot.content[0]!.text!)).toMatchObject({ kind: 'shot', image: '1280x720' });
    expect(ops.map((r) => r.op)).toEqual([
      { kind: 'open', url: 'https://example.com/' },
      { kind: 'click', ref: 5, origin: 'https://example.com', tab: 1, seen: null },
      { kind: 'screenshot' },
    ]);
  });

  it('says bad-request for input it cannot read, and off with no endpoint or key; stderr stays empty', async () => {
    const bad = await run(
      [
        callTool(1, 'browser_click', { ref: 'button five' }),
        callTool(2, 'browser_open', { url: 'javascript:alert(1)' }),
        callTool(3, 'mlx_browser__browser_back', {}),
        callTool(4, 'browser_eval', { code: '1' }),
        callTool(5, 'browser_type', { ref: 'e1' }),
      ],
      { MLX_BROWSER_ENDPOINT: endpoint, MLX_BROWSER_KEY: key },
    );
    expect(bad.stderr).toBe('');
    for (const reply of bad.replies) expect(textOf(reply)).toBe(formatErrorText('bad-request'));
    expect(bad.replies).toHaveLength(5);
    const envs: Array<Record<string, string>> = [
      { MLX_BROWSER_KEY: key },
      { MLX_BROWSER_ENDPOINT: endpoint, MLX_BROWSER_KEY: 'short' },
    ];
    for (const env of envs) {
      const off = await run([callTool(1, 'browser_back', {})], env);
      expect(textOf(off.replies[0])).toBe(formatErrorText('off'));
      expect(off.stderr).toBe('');
    }
    // Nothing allowed it: the host refuses.
    const unasked = await run([callFor(1, 'browser_scroll', {}, 'call_unasked')], {
      MLX_BROWSER_ENDPOINT: endpoint,
      MLX_BROWSER_KEY: key,
    });
    expect(parseBrowserResultText(textOf(unasked.replies[0]))).toMatchObject({ code: 'consent-needed' });
  });

  it('writes only its fixed lines to stderr for a frame that is not JSON or is too large', async () => {
    const out = await run(
      ['{"jsonrpc": "2.0", "id": 1, "method": "ping", oops}\n', `${'x'.repeat(1024 * 1024 + 1)}\n`],
      {},
    );
    expect(out.stderr).toBe(`${STDERR_LINES.badFrame}${STDERR_LINES.frameTooLarge}`);
    expect(out.replies).toEqual([]);
    expect(out.code).toBe(0);
  });

  it('books each tool call when its frame arrives, in frame order; runs them one at a time, in the same order', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlxbq-'));
    const path = join(dir, 'q.sock');
    const booked = new Map<string, string>();
    const lines: string[] = [];
    const seen: string[] = [];
    let open = 0;
    let most = 0;
    const host = createServer((socket: Socket) => {
      let line = '';
      socket.setEncoding('utf8').on('data', (d: string) => {
        line += d;
        if (!line.endsWith('\n')) return;
        const ask = JSON.parse(line) as {
          reserve?: string;
          toolCallId?: string;
          request?: { ref: string };
          run?: string;
        };
        if (ask.reserve !== undefined) {
          booked.set(ask.reserve, ask.request!.ref);
          lines.push(`book ${ask.request!.ref} as ${ask.toolCallId!}`);
          socket.end();
          return;
        }
        const ref = booked.get(ask.run!) ?? 'none';
        lines.push(`run ${ref}`);
        seen.push(ref);
        open += 1;
        most = Math.max(most, open);
        setTimeout(() => {
          open -= 1;
          socket.end(replyLine({ text: formatErrorText('no-tab'), image: null }));
        }, 30);
      });
    });
    await new Promise<void>((resolve) => host.listen(path, resolve));
    try {
      const out = await run(
        [
          `${callFor(1, 'browser_click', { ref: 'e1' }, 'call_1')}${callFor(2, 'browser_click', { ref: 'e2' }, 'call_2')}${callFor(3, 'browser_click', { ref: 'e3' }, 'call_3')}`,
        ],
        { MLX_BROWSER_ENDPOINT: path, MLX_BROWSER_KEY: 'a'.repeat(64) },
      );
      expect(seen).toEqual(['e1', 'e2', 'e3']);
      expect(lines.filter((l) => l.startsWith('book '))).toEqual([
        'book e1 as call_1',
        'book e2 as call_2',
        'book e3 as call_3',
      ]);
      // The later frames were booked while the first call still ran.
      expect(lines.indexOf('book e3 as call_3')).toBeLessThan(lines.indexOf('run e2'));
      expect(most).toBe(1);
      expect(out.replies.map((r) => r.id)).toEqual([1, 2, 3]);
    } finally {
      await new Promise<void>((resolve) => host.close(() => resolve()));
    }
  });

  it('takes a key only when it reads as one', () => {
    expect(readBrowserConfig({ MLX_BROWSER_ENDPOINT: '/s', MLX_BROWSER_KEY: 'short' })).toEqual({
      endpoint: '/s',
      key: '',
      images: false,
    });
    expect(readBrowserConfig({ MLX_BROWSER_KEY: 'a'.repeat(64), MLX_BROWSER_IMAGES: '1' })).toEqual({
      endpoint: '',
      key: 'a'.repeat(64),
      images: true,
    });
  });
});

/** Polls until `check` holds or `ms` pass; never throws, so a test can show what happened instead. */
async function settle(check: () => boolean, ms: number): Promise<void> {
  const end = Date.now() + ms;
  while (!check() && Date.now() < end) await new Promise((resolve) => setTimeout(resolve, 10));
}

describe('mlx_browser cancellation', () => {
  it('MCP cancellation of a held call and a queued one: Hand back runs neither, and neither gets a reply', async () => {
    const USER_CONTROL: AgentTabReply = { ok: false, code: 'user-control', reason: null, page: null, walk: null };
    const seen: AgentTabRequest[] = [];
    const listeners = new Set<(event: AgentTabEvent) => void>();
    let firstClick = true;
    const held: BrowserControl = {
      call: (_id, request) => {
        seen.push(request);
        if (request.op.kind === 'click' && firstClick) {
          firstClick = false;
          return answered(USER_CONTROL);
        }
        return answered(PAGE);
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const holds: boolean[] = [];
    const host = new BrowserService({ dir: join(ROOT, 'held'), control: held });
    host.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: (_key, _owner, on) => holds.push(on),
    });
    await host.fresh();
    const heldKey = host.issueKey('work')!;
    const click: BrowserCall = { tool: 'browser_click', ref: 'e5' };
    const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
    const grants: Array<[BrowserCall, string]> = [
      [click, 'call_1'],
      [snap, 'call_2'],
      [snap, 'call_3'],
    ];
    for (const [c, toolCallId] of grants) {
      host.grant(heldKey, {
        toolCallId,
        tool: c.tool,
        sig: callSignature(c),
        origin: 'https://example.com',
        tab: 1,
        seen: null,
        owner: 'run:r1',
      });
    }
    const child = spawn(process.execPath, [BOOTSTRAP], {
      env: {
        PATH: process.env.PATH ?? '/usr/bin:/bin',
        NODE_NO_WARNINGS: '1',
        MLX_BROWSER_ENDPOINT: host.endpoint,
        MLX_BROWSER_KEY: heldKey,
      },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    child.stdout.setEncoding('utf8').on('data', (d: string) => (stdout += d));
    const replies = (): Array<Record<string, unknown>> =>
      stdout
        .split('\n')
        .filter((l) => l !== '')
        .map((l) => JSON.parse(l) as Record<string, unknown>);
    const exited = new Promise<void>((resolve) => child.on('close', () => resolve()));
    const cancel = (requestId: number): string =>
      frame({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId, reason: 'stopped' } });
    try {
      child.stdin.write(
        `${callFor(1, 'browser_click', { ref: 'e5' }, 'call_1')}${callFor(2, 'browser_snapshot', {}, 'call_2')}`,
      );
      await settle(() => holds.length === 1, 5_000);
      expect(holds).toEqual([true]);
      child.stdin.write(`${cancel(2)}${cancel(1)}${frame({ jsonrpc: '2.0', id: 9, method: 'ping' })}`);
      await settle(() => holds.length === 2, 1_000);
      for (const listener of listeners) listener({ conv: 'c1', kind: 'state', state: 'driving', gen: 0 });
      child.stdin.write(callFor(3, 'browser_snapshot', {}, 'call_3'));
      await settle(() => replies().some((r) => r.id === 3), 5_000);
      child.stdin.end();
      await exited;
      expect(seen.map((r) => r.op.kind)).toEqual(['click', 'snapshot']);
      expect(replies().map((r) => r.id)).toEqual([9, 3]);
      expect(holds).toEqual([true, false]);
    } finally {
      child.kill();
      await host.close();
    }
  });

  it('a queued call cancelled before it reached the host leaves no grant: a later identical call runs as its own owner', async () => {
    const seen: AgentTabRequest[] = [];
    let release = (): void => {};
    const gated: BrowserControl = {
      call: (_id, request) => {
        seen.push(request);
        if (request.op.kind !== 'click') return answered(PAGE);
        return new Promise((resolve) => {
          release = () => resolve({ reply: PAGE, admitted: true, tab: 1 });
        });
      },
      abort: () => {},
      onEvent: () => () => {},
    };
    const host = new BrowserService({ dir: join(ROOT, 'retire'), control: gated });
    host.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    await host.fresh();
    const runKey = host.issueKey('work')!;
    const click: BrowserCall = { tool: 'browser_click', ref: 'e5' };
    const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
    const grant = (c: BrowserCall, owner: string, toolCallId: string): void => {
      host.grant(runKey, {
        toolCallId,
        tool: c.tool,
        sig: callSignature(c),
        origin: 'https://example.com',
        tab: 1,
        seen: null,
        owner,
      });
    };
    grant(click, 'run:r1', 'call_1');
    grant(snap, 'run:r1', 'call_2');
    const child = spawn(process.execPath, [BOOTSTRAP], {
      env: {
        PATH: process.env.PATH ?? '/usr/bin:/bin',
        NODE_NO_WARNINGS: '1',
        MLX_BROWSER_ENDPOINT: host.endpoint,
        MLX_BROWSER_KEY: runKey,
      },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    child.stdout.setEncoding('utf8').on('data', (d: string) => (stdout += d));
    const ids = (): unknown[] =>
      stdout
        .split('\n')
        .filter((l) => l !== '')
        .map((l) => (JSON.parse(l) as Record<string, unknown>).id);
    const exited = new Promise<void>((resolve) => child.on('close', () => resolve()));
    try {
      child.stdin.write(
        `${callFor(1, 'browser_click', { ref: 'e5' }, 'call_1')}${callFor(2, 'browser_snapshot', {}, 'call_2')}`,
      );
      await settle(() => seen.length === 1, 5_000);
      child.stdin.write(
        frame({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: 2, reason: 'stopped' } }),
      );
      grant(snap, 't1', 'call_3');
      release();
      await settle(() => ids().includes(1), 5_000);
      child.stdin.write(callFor(3, 'browser_snapshot', {}, 'call_3'));
      await settle(() => ids().includes(3), 5_000);
      child.stdin.end();
      await exited;
      expect(ids()).toEqual([1, 3]);
      expect(seen.map((r) => [r.op.kind, r.owner])).toEqual([
        ['click', 'run:r1'],
        ['snapshot', 't1'],
      ]);
    } finally {
      child.kill();
      await host.close();
    }
  });
});

/** A reply's error code, or its kind when it is no error. */
function codeOf(reply: Record<string, unknown> | undefined): string | null {
  const parsed = parseBrowserResultText(textOf(reply));
  return parsed === null ? null : parsed.kind === 'error' ? parsed.code : parsed.kind;
}

/** A running `mlx_browser` for `key` of `host` (asking it at `endpoint`): frames in, the parsed reply lines out. */
function serve(host: BrowserService, key: string, endpoint = host.endpoint) {
  const child = spawn(process.execPath, [BOOTSTRAP], {
    env: {
      PATH: process.env.PATH ?? '/usr/bin:/bin',
      NODE_NO_WARNINGS: '1',
      MLX_BROWSER_ENDPOINT: endpoint,
      MLX_BROWSER_KEY: key,
    },
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  let stdout = '';
  child.stdout.setEncoding('utf8').on('data', (d: string) => (stdout += d));
  const exited = new Promise<void>((resolve) => child.on('close', () => resolve()));
  const replies = (): Map<unknown, Record<string, unknown>> =>
    new Map(
      stdout
        .split('\n')
        .filter((l) => l !== '')
        .map((l) => JSON.parse(l) as Record<string, unknown>)
        .map((r) => [r.id, r]),
    );
  return {
    write: (text: string) => child.stdin.write(text),
    replies,
    async end(): Promise<void> {
      child.stdin.end();
      await exited;
    },
    kill: () => child.kill(),
  };
}

describe('mlx_browser and Stop', () => {
  it('calls queued inside mlx_browser: Stop refuses a held call and a helper click queued behind it; a call after Stop runs', async () => {
    const USER_CONTROL: AgentTabReply = { ok: false, code: 'user-control', reason: null, page: null, walk: null };
    const STOPPED: AgentTabReply = { ok: false, code: 'stopped', reason: null, page: null, walk: null };
    const seen: AgentTabRequest[] = [];
    const listeners = new Set<(event: AgentTabEvent) => void>();
    let mainGen = 0;
    const main: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind === 'release' || request.op.kind === 'end' || request.op.kind === 'close')
          return answered(PAGE);
        seen.push(request);
        if (request.gen < mainGen) return answered(STOPPED, false);
        return answered(request.owner === 't1' ? USER_CONTROL : PAGE);
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const holds: boolean[] = [];
    let asked = 0;
    const host = new BrowserService({ dir: join(ROOT, 'stop-queued'), control: main });
    host.attach({
      session: () => {
        asked += 1;
        return { conv: 'c1', images: false };
      },
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: (_key, _owner, on) => holds.push(on),
    });
    await host.fresh();
    const stopKey = host.issueKey('work')!;
    const grant = (c: BrowserCall, owner: string, toolCallId: string): void => {
      host.grant(stopKey, {
        toolCallId,
        tool: c.tool,
        sig: callSignature(c),
        origin: 'https://example.com',
        tab: 1,
        seen: null,
        owner,
      });
    };
    grant({ tool: 'browser_click', ref: 'e5' }, 't1', 'call_1');
    grant({ tool: 'browser_click', ref: 'e7' }, 'run:r1', 'call_2');
    const server = serve(host, stopKey);
    try {
      server.write(callFor(1, 'browser_click', { ref: 'e5' }, 'call_1'));
      await settle(() => holds.length === 1, 5_000);
      expect(holds).toEqual([true]);
      // Call 2's reserve is the next host read: once it is in, call 2 is booked before the Stop.
      const base = asked;
      server.write(
        `${callFor(2, 'browser_click', { ref: 'e7' }, 'call_2')}${frame({ jsonrpc: '2.0', id: 9, method: 'ping' })}`,
      );
      await settle(() => server.replies().has(9) && asked > base, 2_000);
      expect(asked).toBeGreaterThan(base);
      mainGen = 1;
      for (const listener of listeners) listener({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      await settle(() => server.replies().has(2), 5_000);
      grant({ tool: 'browser_snapshot', offset: 0, find: null }, 't2', 'call_3');
      server.write(callFor(3, 'browser_snapshot', {}, 'call_3'));
      await settle(() => server.replies().has(3), 5_000);
      await server.end();
      const replies = server.replies();
      expect([1, 2, 3].map((id) => codeOf(replies.get(id)))).toEqual(['stopped', 'stopped', 'page']);
      expect(seen.map((r) => [r.op.kind, r.owner, r.gen])).toEqual([
        ['click', 't1', 0],
        ['snapshot', 't2', 1],
      ]);
    } finally {
      server.kill();
      await host.close();
    }
  });

  it('H-2: a call cancelled while it waits behind a held one is dropped at once, so Stop leaves its owner eligible', async () => {
    const USER_CONTROL: AgentTabReply = { ok: false, code: 'user-control', reason: null, page: null, walk: null };
    const STOPPED: AgentTabReply = { ok: false, code: 'stopped', reason: null, page: null, walk: null };
    const seen: AgentTabRequest[] = [];
    const listeners = new Set<(event: AgentTabEvent) => void>();
    let mainGen = 0;
    const main: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind === 'release' || request.op.kind === 'end' || request.op.kind === 'close')
          return answered(PAGE);
        seen.push(request);
        if (request.gen < mainGen) return answered(STOPPED, false);
        return answered(request.owner === 't1' ? USER_CONTROL : PAGE);
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const holds: boolean[] = [];
    const host = new BrowserService({ dir: join(ROOT, 'stop-cancelled'), control: main });
    host.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: (_key, _owner, on) => holds.push(on),
    });
    await host.fresh();
    const cancelKey = host.issueKey('work')!;
    // Between mlx_browser and the host: each line it passes, once the host closed that connection.
    const proxyPath = join(mkdtempSync(join(tmpdir(), 'mlxbp-')), 'p.sock');
    const passed: string[] = [];
    const proxy = createServer((socket: Socket) => {
      let line = '';
      socket.setEncoding('utf8');
      const onData = (d: string): void => {
        line += d;
        if (!line.includes('\n')) return;
        socket.off('data', onData);
        const first = line;
        const up = connect(host.endpoint, () => up.write(first));
        up.on('data', (b: Buffer) => socket.write(b));
        up.on('close', () => {
          passed.push(first);
          socket.end();
        });
        up.on('error', () => socket.destroy());
        socket.on('close', () => up.destroy());
      };
      socket.on('data', onData);
      socket.on('error', () => {});
    });
    await new Promise<void>((resolve) => proxy.listen(proxyPath, resolve));
    const grant = (c: BrowserCall, owner: string, toolCallId: string): void => {
      host.grant(cancelKey, {
        toolCallId,
        tool: c.tool,
        sig: callSignature(c),
        origin: 'https://example.com',
        tab: 1,
        seen: null,
        owner,
      });
    };
    const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
    grant({ tool: 'browser_click', ref: 'e5' }, 't1', 'call_1');
    grant(snap, 'run:r1', 'call_2');
    const lines = (word: string): number => passed.filter((l) => l.includes(`"${word}"`)).length;
    const server = serve(host, cancelKey, proxyPath);
    try {
      server.write(callFor(1, 'browser_click', { ref: 'e5' }, 'call_1'));
      await settle(() => holds.length === 1, 5_000);
      expect(holds).toEqual([true]);
      server.write(callFor(2, 'browser_snapshot', {}, 'call_2'));
      await settle(() => lines('reserve') === 2, 2_000);
      expect(lines('reserve')).toBe(2);
      server.write(
        frame({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: 2, reason: 'timeout' } }),
      );
      await settle(() => lines('drop') === 1, 2_000);
      mainGen = 1;
      for (const listener of listeners) listener({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      await settle(() => server.replies().has(1), 5_000);
      grant(snap, 'run:r1', 'call_3');
      server.write(callFor(3, 'browser_snapshot', {}, 'call_3'));
      await settle(() => server.replies().has(3), 5_000);
      await server.end();
      const replies = server.replies();
      expect([...replies.keys()]).toEqual([1, 3]);
      expect([1, 3].map((id) => codeOf(replies.get(id)))).toEqual(['stopped', 'page']);
      expect(seen.map((r) => [r.op.kind, r.owner, r.gen])).toEqual([
        ['click', 't1', 0],
        ['snapshot', 'run:r1', 1],
      ]);
      expect(lines('drop')).toBe(1);
    } finally {
      server.kill();
      await new Promise<void>((resolve) => proxy.close(() => resolve()));
      await host.close();
    }
  });

  it('R14 H-1: a call cancelled before its booking is sent (an earlier one is slow) never books, so Stop leaves its owner eligible', async () => {
    const STOPPED: AgentTabReply = { ok: false, code: 'stopped', reason: null, page: null, walk: null };
    const seen: AgentTabRequest[] = [];
    const listeners = new Set<(event: AgentTabEvent) => void>();
    let mainGen = 0;
    const main: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind === 'release' || request.op.kind === 'end' || request.op.kind === 'close')
          return answered(PAGE);
        seen.push(request);
        if (request.gen < mainGen) return answered(STOPPED, false);
        return answered(PAGE);
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const host = new BrowserService({ dir: join(ROOT, 'stop-unsent'), control: main });
    host.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    await host.fresh();
    const unsentKey = host.issueKey('work')!;
    // Between mlx_browser and the host: holds the first booking until `releaseFirst`, every drop until `releaseDrops`.
    const proxyPath = join(mkdtempSync(join(tmpdir(), 'mlxbp-')), 'p.sock');
    const held: string[] = [];
    const passed: string[] = [];
    let firstHeld = false;
    let releaseFirst = (): void => {};
    const firstGate = new Promise<void>((resolve) => (releaseFirst = resolve));
    let releaseDrops = (): void => {};
    const dropGate = new Promise<void>((resolve) => (releaseDrops = resolve));
    const proxy = createServer((socket: Socket) => {
      let line = '';
      socket.setEncoding('utf8');
      const onData = (d: string): void => {
        line += d;
        if (!line.includes('\n')) return;
        socket.off('data', onData);
        const first = line;
        const forward = (): void => {
          const up = connect(host.endpoint, () => up.write(first));
          up.on('data', (b: Buffer) => socket.write(b));
          up.on('close', () => {
            passed.push(first);
            socket.end();
          });
          up.on('error', () => socket.destroy());
          socket.on('close', () => up.destroy());
        };
        if (!firstHeld && first.includes('"reserve"')) {
          firstHeld = true;
          held.push(first);
          void firstGate.then(forward);
        } else if (first.includes('"drop"')) void dropGate.then(forward);
        else forward();
      };
      socket.on('data', onData);
      socket.on('error', () => {});
    });
    await new Promise<void>((resolve) => proxy.listen(proxyPath, resolve));
    const grant = (c: BrowserCall, owner: string, toolCallId: string): void => {
      host.grant(unsentKey, {
        toolCallId,
        tool: c.tool,
        sig: callSignature(c),
        origin: 'https://example.com',
        tab: 1,
        seen: null,
        owner,
      });
    };
    const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
    grant(snap, 't1', 'call_1');
    grant(snap, 'run:r1', 'call_2');
    const server = serve(host, unsentKey, proxyPath);
    try {
      server.write(`${callFor(1, 'browser_snapshot', {}, 'call_1')}${callFor(2, 'browser_snapshot', {}, 'call_2')}`);
      await settle(() => held.length === 1, 5_000);
      server.write(
        `${frame({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: 2, reason: 'timeout' } })}${frame({ jsonrpc: '2.0', id: 9, method: 'ping' })}`,
      );
      await settle(() => server.replies().has(9), 2_000);
      releaseFirst();
      // The host has taken whatever mlx_browser sent for call 2 in place of its booking; its drop is still held.
      await settle(() => passed.some((l) => l.includes('"call_2"')) && server.replies().has(1), 5_000);
      mainGen = 1;
      for (const listener of listeners) listener({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      releaseDrops();
      grant(snap, 'run:r1', 'call_3');
      server.write(callFor(3, 'browser_snapshot', {}, 'call_3'));
      await settle(() => server.replies().has(3), 5_000);
      // The cancelled call spent its grant: a frame naming its request again runs nothing.
      server.write(callFor(4, 'browser_snapshot', {}, 'call_2'));
      await settle(() => server.replies().has(4), 5_000);
      await server.end();
      const replies = server.replies();
      expect([...replies.keys()].filter((id) => id !== 9)).toEqual([1, 3, 4]);
      expect([1, 3, 4].map((id) => codeOf(replies.get(id)))).toEqual(['page', 'page', 'consent-needed']);
      expect(seen.map((r) => [r.op.kind, r.owner, r.gen])).toEqual([
        ['snapshot', 't1', 0],
        ['snapshot', 'run:r1', 1],
      ]);
    } finally {
      server.kill();
      await new Promise<void>((resolve) => proxy.close(() => resolve()));
      await host.close();
    }
  });

  it('R15 H-3: the queue head cancelled while its booking connection opens sends a retire in its place, never a booking, so Stop leaves its owner eligible', async () => {
    const STOPPED: AgentTabReply = { ok: false, code: 'stopped', reason: null, page: null, walk: null };
    const seen: AgentTabRequest[] = [];
    const listeners = new Set<(event: AgentTabEvent) => void>();
    let mainGen = 0;
    const main: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind === 'release' || request.op.kind === 'end' || request.op.kind === 'close')
          return answered(PAGE);
        seen.push(request);
        if (request.gen < mainGen) return answered(STOPPED, false);
        return answered(PAGE);
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const told: string[] = [];
    const host = new BrowserService({ dir: join(ROOT, 'stop-connecting'), control: main });
    host.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: () => {},
      stopped: (_key, owner) => told.push(owner),
    });
    await host.fresh();
    const connectingKey = host.issueKey('work')!;
    // Between mlx_browser and the host: each line it passes, once the host closed that connection; drops wait.
    const proxyPath = join(mkdtempSync(join(tmpdir(), 'mlxbp-')), 'p.sock');
    const passed: string[] = [];
    let releaseDrops = (): void => {};
    const dropGate = new Promise<void>((resolve) => (releaseDrops = resolve));
    const proxy = createServer((socket: Socket) => {
      let line = '';
      socket.setEncoding('utf8');
      const onData = (d: string): void => {
        line += d;
        if (!line.includes('\n')) return;
        socket.off('data', onData);
        const first = line;
        const forward = (): void => {
          const up = connect(host.endpoint, () => up.write(first));
          up.on('data', (b: Buffer) => socket.write(b));
          up.on('close', () => {
            passed.push(first);
            socket.end();
          });
          up.on('error', () => socket.destroy());
          socket.on('close', () => up.destroy());
        };
        if (first.includes('"drop"')) void dropGate.then(forward);
        else forward();
      };
      socket.on('data', onData);
      socket.on('error', () => {});
    });
    await new Promise<void>((resolve) => proxy.listen(proxyPath, resolve));
    const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
    const grant = (toolCallId: string): void => {
      host.grant(connectingKey, {
        toolCallId,
        tool: snap.tool,
        sig: callSignature(snap),
        origin: 'https://example.com',
        tab: 1,
        seen: null,
        owner: 'run:r1',
      });
    };
    const request = (id: number, toolCallId: string) => ({
      jsonrpc: '2.0',
      id,
      method: 'tools/call',
      params: { name: 'browser_snapshot', arguments: {}, _meta: { 'x.ai/toolCallId': toolCallId } },
    });
    let opened = 0;
    const tools = new BrowserTools(
      { endpoint: proxyPath, key: connectingKey, images: false },
      {
        ...PRODUCTION_DEPS,
        reserve: (...args) => {
          opened += 1;
          return PRODUCTION_DEPS.reserve(...args);
        },
      },
    );
    const queue = new CallQueue();
    // As `server.ts` takes a `tools/call` frame.
    const take = (id: number, toolCallId: string, done: () => void): (() => boolean) => {
      const booking = tools.reserve('browser_snapshot', {}, toolCallId);
      let started = false;
      queue.push(
        id,
        async (signal) => {
          started = true;
          const out = await answerFrame(request(id, toolCallId), tools, signal, booking);
          if (out !== null && !signal.aborted) replies.set(id, out);
          done();
        },
        () => tools.drop(booking),
      );
      return () => started;
    };
    const replies = new Map<number, Record<string, unknown>>();
    const lines = (word: string, toolCallId: string): number =>
      passed.filter((l) => l.includes(`"${word}"`) && l.includes(`"${toolCallId}"`)).length;
    try {
      grant('call_2');
      let cancelledDone = false;
      const started = take(2, 'call_2', () => (cancelledDone = true));
      // Microtasks only: the head starts and its booking's connection opens, but no I/O event ran, so no line went out.
      for (let i = 0; i < 100 && !(started() && opened === 1); i++) await Promise.resolve();
      expect([started(), opened]).toEqual([true, 1]);
      queue.cancel(2);
      await settle(() => passed.some((l) => l.includes('"call_2"')), 2_000);
      mainGen = 1;
      for (const listener of listeners) listener({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      expect(told).toEqual([]);
      expect([lines('reserve', 'call_2'), lines('retire', 'call_2')]).toEqual([0, 1]);
      releaseDrops();
      await settle(() => cancelledDone, 5_000);
      grant('call_3');
      let freshDone = false;
      take(3, 'call_3', () => (freshDone = true));
      await settle(() => freshDone, 5_000);
      expect([...replies.keys()]).toEqual([3]);
      expect(codeOf(replies.get(3))).toBe('page');
      expect(seen.map((r) => [r.op.kind, r.owner, r.gen])).toEqual([['snapshot', 'run:r1', 1]]);
    } finally {
      releaseDrops();
      await new Promise<void>((resolve) => proxy.close(() => resolve()));
      await host.close();
    }
  });

  it('G-2: a call allowed before Stop whose booking reaches the host after it never runs at MAIN and answers stopped', async () => {
    const STOPPED: AgentTabReply = { ok: false, code: 'stopped', reason: null, page: null, walk: null };
    const seen: AgentTabRequest[] = [];
    const ran: AgentTabRequest[] = [];
    const listeners = new Set<(event: AgentTabEvent) => void>();
    let mainGen = 0;
    const main: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind === 'release' || request.op.kind === 'end' || request.op.kind === 'close')
          return answered(PAGE);
        seen.push(request);
        // As MAIN: a call stamped below the tab's stop generation is refused before it is admitted.
        if (request.gen < mainGen) return answered(STOPPED, false);
        ran.push(request);
        return answered(PAGE);
      },
      abort: () => {},
      onEvent: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    };
    const host = new BrowserService({ dir: join(ROOT, 'stop-late-book'), control: main });
    host.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    await host.fresh();
    const lateKey = host.issueKey('work')!;
    // Between mlx_browser and the host: holds the booking line of the frame until released.
    const proxyPath = join(mkdtempSync(join(tmpdir(), 'mlxbp-')), 'p.sock');
    const held: string[] = [];
    let open = false;
    let release = (): void => {};
    const gate = new Promise<void>((resolve) => {
      release = () => {
        open = true;
        resolve();
      };
    });
    const proxy = createServer((socket: Socket) => {
      let line = '';
      socket.setEncoding('utf8');
      const onData = (d: string): void => {
        line += d;
        if (!line.includes('\n')) return;
        socket.off('data', onData);
        const first = line;
        const forward = (): void => {
          const up = connect(host.endpoint, () => up.write(first));
          up.on('data', (b: Buffer) => socket.write(b));
          up.on('close', () => socket.end());
          up.on('error', () => socket.destroy());
          socket.on('close', () => up.destroy());
        };
        if (!open && first.includes('"reserve"')) {
          held.push(first);
          void gate.then(forward);
        } else forward();
      };
      socket.on('data', onData);
      socket.on('error', () => {});
    });
    await new Promise<void>((resolve) => proxy.listen(proxyPath, resolve));
    const click: BrowserCall = { tool: 'browser_click', ref: 'e7' };
    host.grant(lateKey, {
      toolCallId: 'call_helper',
      tool: click.tool,
      sig: callSignature(click),
      origin: 'https://example.com',
      tab: 1,
      seen: null,
      owner: 'run:r1',
      helper: true,
    });
    const server = serve(host, lateKey, proxyPath);
    try {
      server.write(callFor(1, 'browser_click', { ref: 'e7' }, 'call_helper'));
      // mlx_browser took the frame and sent its booking; the host has not seen it yet.
      await settle(() => held.length === 1, 5_000);
      expect(held).toHaveLength(1);
      mainGen = 1;
      for (const listener of listeners) listener({ conv: 'c1', kind: 'stop', gen: 1, owners: [] });
      release();
      await settle(() => server.replies().has(1), 5_000);
      await server.end();
      expect(codeOf(server.replies().get(1))).toBe('stopped');
      expect(ran).toEqual([]);
      expect(seen.map((r) => [r.op.kind, r.owner, r.gen])).toEqual([['click', 'run:r1', 0]]);
    } finally {
      server.kill();
      await new Promise<void>((resolve) => proxy.close(() => resolve()));
      await host.close();
    }
  });
});

describe('mlx_browser grant binding', () => {
  it('G-1: identical parent and helper calls sent in reverse order each take the grant of their own request', async () => {
    const seen: AgentTabRequest[] = [];
    const shooting: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind === 'release' || request.op.kind === 'end' || request.op.kind === 'close')
          return answered(PAGE);
        seen.push(request);
        if (request.op.kind === 'screenshot') {
          return answered({ ...PAGE, walk: null, image: { data: 'AAECAw==', width: 1280, height: 720 } });
        }
        return answered(PAGE);
      },
      abort: () => {},
      onEvent: () => () => {},
    };
    const host = new BrowserService({ dir: join(ROOT, 'bind-order'), control: shooting });
    host.attach({
      session: () => ({ conv: 'c1', images: true }),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    await host.fresh();
    const bindKey = host.issueKey('work')!;
    const shot: BrowserCall = { tool: 'browser_screenshot' };
    const click: BrowserCall = { tool: 'browser_click', ref: 'e5' };
    const grant = (c: BrowserCall, toolCallId: string, owner: string, helper: boolean): void => {
      host.grant(bindKey, {
        toolCallId,
        tool: c.tool,
        sig: callSignature(c),
        origin: 'https://example.com',
        tab: 1,
        seen: null,
        owner,
        ...(helper ? { helper: true as const } : {}),
      });
    };
    // The vision parent is allowed first, then a helper of a run asks for the same two calls.
    grant(shot, 'call-parent-shot', 't1', false);
    grant(click, 'call-parent-click', 't1', false);
    grant(shot, 'call-helper-shot', 'run:r1', true);
    grant(click, 'call-helper-click', 'run:r1', true);
    const server = serve(host, bindKey);
    try {
      server.write(
        [
          callFor(1, 'browser_screenshot', {}, 'call-helper-shot'),
          callFor(2, 'browser_click', { ref: 'e5' }, 'call-helper-click'),
          callFor(3, 'browser_screenshot', {}, 'call-parent-shot'),
          callFor(4, 'browser_click', { ref: 'e5' }, 'call-parent-click'),
        ].join(''),
      );
      await settle(() => [1, 2, 3, 4].every((id) => server.replies().has(id)), 5_000);
      await server.end();
      const replies = server.replies();
      expect([1, 2, 3, 4].map((id) => codeOf(replies.get(id)))).toEqual(['no-vision', 'page', 'shot', 'page']);
      expect(resultOf(replies.get(1)).content).toHaveLength(1);
      expect(resultOf(replies.get(3)).content[1]).toEqual({ type: 'image', mimeType: 'image/jpeg', data: 'AAECAw==' });
      expect(seen.map((r) => [r.op.kind, r.owner])).toEqual([
        ['click', 'run:r1'],
        ['screenshot', 't1'],
        ['click', 't1'],
      ]);
    } finally {
      server.kill();
      await host.close();
    }
  });

  it('G-1: a frame with no tool call id gets the update line, and one whose id has no grant is refused', async () => {
    const seen: AgentTabRequest[] = [];
    const main: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind !== 'release' && request.op.kind !== 'end' && request.op.kind !== 'close')
          seen.push(request);
        return answered(PAGE);
      },
      abort: () => {},
      onEvent: () => () => {},
    };
    const host = new BrowserService({ dir: join(ROOT, 'bind-id'), control: main });
    host.attach({
      session: () => ({ conv: 'c1', images: false }),
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    await host.fresh();
    const idKey = host.issueKey('chat')!;
    const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
    host.grant(idKey, {
      toolCallId: 'call-a',
      tool: snap.tool,
      sig: callSignature(snap),
      origin: null,
      tab: null,
      seen: null,
      owner: 't1',
    });
    const server = serve(host, idKey);
    try {
      server.write(
        [
          callTool(1, 'browser_snapshot', {}),
          callFor(2, 'browser_snapshot', {}, 'call-b'),
          callFor(3, 'browser_snapshot', {}, ''),
          callFor(4, 'browser_snapshot', {}, 'call-a'),
        ].join(''),
      );
      await settle(() => [1, 2, 3, 4].every((id) => server.replies().has(id)), 5_000);
      await server.end();
      const replies = server.replies();
      expect(textOf(replies.get(1))).toBe(formatErrorText('off', 'the agent needs an update'));
      expect(textOf(replies.get(3))).toBe(formatErrorText('off', 'the agent needs an update'));
      expect(codeOf(replies.get(2))).toBe('consent-needed');
      expect(codeOf(replies.get(4))).toBe('page');
      expect(seen.map((r) => [r.op.kind, r.owner])).toEqual([['snapshot', 't1']]);
    } finally {
      server.kill();
      await host.close();
    }
  });
});

describe('mlx_browser late cancel', () => {
  it("a late cancel of a helper's queued call, after the helper ended, leaves a typed turn's identical call its grant", async () => {
    const seen: AgentTabRequest[] = [];
    let release = (): void => {};
    const gated: BrowserControl = {
      call: (_id, request) => {
        if (request.op.kind === 'release' || request.op.kind === 'end' || request.op.kind === 'close')
          return answered(PAGE);
        seen.push(request);
        if (request.op.kind !== 'click') return answered(PAGE);
        return new Promise((resolve) => {
          release = () => resolve({ reply: PAGE, admitted: true, tab: 1 });
        });
      },
      abort: () => {},
      onEvent: () => () => {},
    };
    let asked = 0;
    const host = new BrowserService({ dir: join(ROOT, 'late-cancel'), control: gated });
    host.attach({
      session: () => {
        asked += 1;
        return { conv: 'c1', images: false };
      },
      allowsOpen: () => true,
      ledgerAdd: () => {},
      holdCap: () => {},
    });
    await host.fresh();
    const lateKey = host.issueKey('work')!;
    const snap: BrowserCall = { tool: 'browser_snapshot', offset: 0, find: null };
    const grant = (c: BrowserCall, owner: string, toolCallId: string): void => {
      host.grant(lateKey, {
        toolCallId,
        tool: c.tool,
        sig: callSignature(c),
        origin: 'https://example.com',
        tab: 1,
        seen: null,
        owner,
      });
    };
    grant({ tool: 'browser_click', ref: 'e5' }, 't1', 'call_1');
    grant(snap, 'run:r1', 'call_2');
    const server = serve(host, lateKey);
    try {
      server.write(callFor(1, 'browser_click', { ref: 'e5' }, 'call_1'));
      await settle(() => seen.length === 1, 5_000);
      // Call 2's reserve is the next host read: once it is in, the cancel below comes after its booking.
      const base = asked;
      server.write(
        `${callFor(2, 'browser_snapshot', {}, 'call_2')}${frame({ jsonrpc: '2.0', id: 9, method: 'ping' })}`,
      );
      await settle(() => server.replies().has(9) && asked > base, 2_000);
      expect(asked).toBeGreaterThan(base);
      server.write(
        frame({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: 2, reason: 'stopped' } }),
      );
      host.ownerEnded(lateKey, 'run:r1');
      grant(snap, 't2', 'call_3');
      server.write(
        `${callFor(3, 'browser_snapshot', {}, 'call_3')}${frame({ jsonrpc: '2.0', id: 10, method: 'ping' })}`,
      );
      await settle(() => server.replies().has(10), 2_000);
      release();
      await settle(() => server.replies().has(3), 5_000);
      await server.end();
      const replies = server.replies();
      expect([...replies.keys()].filter((id) => id !== 9 && id !== 10)).toEqual([1, 3]);
      expect(codeOf(replies.get(3))).toBe('page');
      expect(seen.map((r) => [r.op.kind, r.owner])).toEqual([
        ['click', 't1'],
        ['snapshot', 't2'],
      ]);
    } finally {
      server.kill();
      await host.close();
    }
  });
});

describe('mlx_browser source', () => {
  const files = readdirSync(BROWSER_DIR, { recursive: true })
    .map(String)
    .filter((f) => f.endsWith('.ts'));

  it('scrubs its secrets from the env', () => {
    const env: NodeJS.ProcessEnv = {
      MLX_BROWSER_ENDPOINT: 'x',
      MLX_BROWSER_KEY: 'k',
      MLX_BROWSER_IMAGES: '1',
      MLX_GMAIL_KEY: 'k',
      PORTATO_GOOGLE_CLIENT_SECRET: 's',
      XAI_API_KEY: 'k',
      OPENAI_API_KEY: 'k',
      GITHUB_TOKEN: 't',
      AWS_SECRET: 's',
      PATH: '/bin',
      HOME: '/h',
    };
    scrubEnv(env);
    expect(env).toEqual({ PATH: '/bin', HOME: '/h' });
  });

  it('never names console', () => {
    for (const file of files) {
      const text = readFileSync(join(BROWSER_DIR, file), 'utf8');
      expect([file, text.includes('console')]).toEqual([file, false]);
    }
  });

  it('loads only its own small set of files', () => {
    const loaded = new Set<string>();
    const visit = (file: string): void => {
      if (loaded.has(file)) return;
      loaded.add(file);
      const text = readFileSync(join(BROWSER_DIR, file), 'utf8');
      for (const line of text.split('\n')) {
        const at = line.indexOf("from './");
        if (at === -1) continue;
        const spec = line.slice(at + "from './".length, line.indexOf("'", at + 6));
        visit(spec.endsWith('.js') ? `${spec.slice(0, -3)}.ts` : spec);
      }
    };
    visit('server.ts');
    expect([...loaded].sort()).toEqual([
      'args.ts',
      'broker-client.ts',
      'broker-wire.ts',
      'errors.ts',
      'mcp.ts',
      'result-text.ts',
      'server.ts',
      'tools.ts',
    ]);
  });

  it('imports only node: built-ins and its own folder', () => {
    for (const file of files) {
      const text = readFileSync(join(BROWSER_DIR, file), 'utf8');
      for (const line of text.split('\n')) {
        const at = line.indexOf(" from '");
        if (!line.startsWith('import ') && !line.startsWith('export ') && !line.startsWith('} from ')) continue;
        if (at === -1 && !line.startsWith('} from ')) continue;
        const start = line.indexOf("'") + 1;
        const spec = line.slice(start, line.indexOf("'", start));
        const own = spec.startsWith('./') && !spec.includes('/', 2);
        expect([file, spec, spec.startsWith('node:') || own]).toEqual([file, spec, true]);
      }
    }
  });
});
