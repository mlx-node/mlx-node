/**
 * The `mlx_logins` server: its wire with the host (exact keys and caps both ways), the two tools' schemas and argument
 * reading, the one-line result text of every answer and every reason, the env it scrubs, one run over stdio from the
 * TypeScript source, and the source rules (Node built-ins and its own folder only, fixed stderr lines, no console).
 */

import { spawn } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import {
  askLine,
  CLIENT_WAIT_MS,
  FILL_BUDGET_MS,
  isLoginId,
  LIST_BUDGET_MS,
  LOGIN_REASONS,
  LOGINS_REPLY_MAX,
  LOGINS_REQUEST_MAX,
  parseLoginsAsk,
  readReplyLine,
  REASON_MAX_CHARS,
  replyLine,
  SITE_MAX_CHARS,
  type FillLoginResult,
  type LoginReason,
  type LoginsAnswer,
  type LoginsRequest,
} from '../src/chat/logins/broker-wire.js';
import { answerFrame, RunningCalls, STDERR_LINES } from '../src/chat/logins/mcp.js';
import { formatFailureText, formatFillText, formatListText, oneJsonLine } from '../src/chat/logins/result-text.js';
import {
  fillArgs,
  listArgs,
  LoginsTools,
  MAX_CALLS_IN_FLIGHT,
  readLoginsConfig,
  scrubEnv,
  TOOL_DEFINITIONS,
} from '../src/chat/logins/tools.js';
import type { FilledPart } from '../src/onepassword/peek-types.js';

const LOGINS_DIR = fileURLToPath(new URL('../src/chat/logins/', import.meta.url));
const BOOTSTRAP = join(LOGINS_DIR, 'server-ts-bootstrap.ts');
const KEY = 'a'.repeat(64);
const TARGET = { endpoint: '/r/logins/l.sock', key: KEY };
const CONFIG = TARGET;

const BOARD_LIST = [{ id: 'pb_7f3a0000', title: 'Example Cloud', username: 'alex@example.com' }];

describe('the wire', () => {
  it('reads a request line with exactly its keys', () => {
    const list: LoginsRequest = { tool: 'list_logins', site: 'console.example.com' };
    const fill: LoginsRequest = { tool: 'fill_login', id: 'pb_7f3a0000', reason: 'To open the console' };
    expect(parseLoginsAsk(askLine(KEY, list))).toEqual({ key: KEY, request: list });
    expect(parseLoginsAsk(askLine(KEY, fill))).toEqual({ key: KEY, request: fill });
    expect(parseLoginsAsk(askLine(KEY, { ...fill, reason: null }))).toEqual({
      key: KEY,
      request: { ...fill, reason: null },
    });
    const line = (value: unknown): string => JSON.stringify(value);
    for (const bad of [
      line({ v: 1, key: KEY, request: list, extra: 1 }),
      line({ v: 2, key: KEY, request: list }),
      line({ v: 1, key: 'A'.repeat(64), request: list }),
      line({ v: 1, key: KEY.slice(1), request: list }),
      line({ v: 1, key: KEY, request: { ...list, password: 'x' } }),
      line({ v: 1, key: KEY, request: { tool: 'list_logins' } }),
      line({ v: 1, key: KEY, request: { tool: 'list_logins', site: '' } }),
      line({ v: 1, key: KEY, request: { tool: 'list_logins', site: ' x.com' } }),
      line({ v: 1, key: KEY, request: { tool: 'list_logins', site: 'x'.repeat(SITE_MAX_CHARS + 1) } }),
      line({ v: 1, key: KEY, request: { tool: 'fill_login', id: 'pb_7f3a0000' } }),
      line({ v: 1, key: KEY, request: { ...fill, id: 'op://vault/item' } }),
      line({ v: 1, key: KEY, request: { ...fill, id: 'PB_7F3A0000' } }),
      line({ v: 1, key: KEY, request: { ...fill, reason: '' } }),
      line({ v: 1, key: KEY, request: { ...fill, reason: 'x'.repeat(REASON_MAX_CHARS + 1) } }),
      line({ v: 1, key: KEY, request: { ...fill, reason: 3 } }),
      line({ v: 1, key: KEY, request: { tool: 'reveal_login', id: 'pb_7f3a0000' } }),
      line({ v: 1, key: KEY, request: [] }),
      'not json',
    ]) {
      expect([bad, parseLoginsAsk(bad)]).toEqual([bad, null]);
    }
    expect(
      parseLoginsAsk(line({ v: 1, key: KEY, request: { ...fill, reason: 'x'.repeat(REASON_MAX_CHARS) } })),
    ).not.toBeNull();
  });

  it('fits the longest request the server sends inside the request cap', () => {
    const site = 'ࠀ'.repeat(SITE_MAX_CHARS);
    const reason = '"'.repeat(REASON_MAX_CHARS);
    for (const request of [
      { tool: 'list_logins', site },
      { tool: 'fill_login', id: 'pb_7f3a0000', reason },
    ] as const) {
      expect(Buffer.byteLength(askLine(KEY, request))).toBeLessThanOrEqual(LOGINS_REQUEST_MAX);
    }
  });

  it('reads a reply line with exactly the keys of the tool asked', () => {
    const fill: FillLoginResult = {
      ok: true,
      filled: ['username', 'password'],
      site: 'console.example.com',
      title: 'T',
    };
    expect(readReplyLine(replyLine(BOARD_LIST), 'list_logins')).toEqual(BOARD_LIST);
    expect(readReplyLine(replyLine([]), 'list_logins')).toEqual([]);
    expect(readReplyLine(replyLine(fill), 'fill_login')).toEqual(fill);
    for (const reason of LOGIN_REASONS) {
      for (const tool of ['list_logins', 'fill_login'] as const) {
        expect(readReplyLine(replyLine({ ok: false, reason }), tool)).toEqual({ ok: false, reason });
      }
    }
    const line = (answer: unknown): string => JSON.stringify({ answer });
    for (const [text, tool] of [
      [replyLine(fill), 'list_logins'],
      [replyLine(BOARD_LIST), 'fill_login'],
      [line([{ ...BOARD_LIST[0], password: 'S3CRET' }]), 'list_logins'],
      [line([{ id: 'pb_7f3a0000', title: 'T' }]), 'list_logins'],
      [line([BOARD_LIST[0], BOARD_LIST[0]]), 'list_logins'],
      [line([{ ...BOARD_LIST[0], id: 'item-uuid' }]), 'list_logins'],
      [line({ ...fill, value: 'S3CRET' }), 'fill_login'],
      [line({ ...fill, filled: ['password', 'password'] }), 'fill_login'],
      [line({ ...fill, filled: ['secret'] }), 'fill_login'],
      [line({ ...fill, filled: [] }), 'fill_login'],
      [line({ ...fill, site: '' }), 'fill_login'],
      [line({ ok: false, reason: 'S3CRET' }), 'fill_login'],
      [line({ ok: false, reason: 'denied', detail: 'x' }), 'fill_login'],
      [JSON.stringify({ answer: [], more: 1 }), 'list_logins'],
      [JSON.stringify({ text: '[]' }), 'list_logins'],
      ['[]', 'list_logins'],
      ['{', 'list_logins'],
    ] as const) {
      expect([text, readReplyLine(text, tool)]).toEqual([text, null]);
    }
  });

  it('cuts a list from its end to fit the reply cap, and a fill that cannot fit is unavailable', () => {
    const long = Array.from({ length: 40 }, (_, i) => ({
      id: `pb_${i.toString(16).padStart(8, '0')}`,
      title: '\u0000'.repeat(256),
      username: null,
    }));
    const line = replyLine(long);
    expect(Buffer.byteLength(line)).toBeLessThanOrEqual(LOGINS_REPLY_MAX);
    const read = readReplyLine(line, 'list_logins') as Array<{ id: string }>;
    expect(read.length).toBeGreaterThan(0);
    expect(read.length).toBeLessThan(long.length);
    expect(read.map((l) => l.id)).toEqual(long.slice(0, read.length).map((l) => l.id));
    const huge = { ok: true, filled: ['password'], site: 'x'.repeat(LOGINS_REPLY_MAX), title: '' } as FillLoginResult;
    expect(readReplyLine(replyLine(huge), 'fill_login')).toEqual({ ok: false, reason: 'unavailable' });
  });

  it('gives the client longer than the host and the fill room for the card and 1Password', () => {
    expect(LIST_BUDGET_MS).toBe(10_000);
    expect(FILL_BUDGET_MS).toBe(7 * 60_000);
    expect(CLIENT_WAIT_MS).toBe(FILL_BUDGET_MS + 30_000);
    expect(isLoginId('pb_7f3a0000')).toBe(true);
    expect(isLoginId('pb_7f3a')).toBe(false);
  });

  it('names the filled parts of the dashboard copy of the peek wire', () => {
    expectTypeOf<Extract<FillLoginResult, { ok: true }>['filled'][number]>().toEqualTypeOf<FilledPart>();
  });
});

describe('result text', () => {
  it('is the board shape: one JSON line of ids, titles and usernames', () => {
    expect(formatListText(BOARD_LIST)).toBe(
      '[{"id":"pb_7f3a0000","title":"Example Cloud","username":"alex@example.com"}]',
    );
    expect(formatListText([])).toBe('[]');
    expect(
      formatFillText({
        ok: true,
        filled: ['username', 'password'],
        site: 'console.example.com',
        title: 'Example Cloud',
      }),
    ).toBe('{"ok":true,"filled":["username","password"],"site":"console.example.com","title":"Example Cloud"}');
    expect(
      formatFillText({ ok: true, filled: ['one-time code'], site: 'console.example.com', title: 'Example Cloud' }),
    ).toBe('{"ok":true,"filled":["one-time code"],"site":"console.example.com","title":"Example Cloud"}');
  });

  it('writes every reason as ok false with that reason, from both tools', () => {
    expect(LOGIN_REASONS).toHaveLength(16);
    expectTypeOf<(typeof LOGIN_REASONS)[number]>().toEqualTypeOf<LoginReason>();
    for (const reason of LOGIN_REASONS) {
      const text = `{"ok":false,"reason":"${reason}"}`;
      expect(formatFailureText(reason)).toBe(text);
      expect(formatListText({ ok: false, reason })).toBe(text);
      expect(formatFillText({ ok: false, reason })).toBe(text);
    }
  });

  it('keeps a title on one line', () => {
    const text = formatListText([{ id: 'pb_00000000', title: 'a\nb c d', username: null }]);
    expect(text.includes('\n')).toBe(false);
    expect(text.includes(' ') || text.includes(' ')).toBe(false);
    expect(JSON.parse(text)).toEqual([{ id: 'pb_00000000', title: 'a\nb c d', username: null }]);
    expect(oneJsonLine(' ')).toBe('"\\u2028"');
  });
});

describe('the tools', () => {
  it('take only a site, and an id with an optional reason', () => {
    expect(TOOL_DEFINITIONS.map((t) => t.name)).toEqual(['list_logins', 'fill_login']);
    const [list, fill] = TOOL_DEFINITIONS;
    expect(list.inputSchema.additionalProperties).toBe(false);
    expect(Object.keys(list.inputSchema.properties)).toEqual(['site']);
    expect(list.inputSchema.required).toEqual(['site']);
    expect(fill.inputSchema.additionalProperties).toBe(false);
    expect(Object.keys(fill.inputSchema.properties)).toEqual(['id', 'reason']);
    expect(fill.inputSchema.required).toEqual(['id']);
    expect(fill.inputSchema.properties.reason.maxLength).toBe(200);
  });

  it('reads the arguments leniently where that is safe', () => {
    expect(listArgs({ site: '  console.example.com ' })).toEqual({ site: 'console.example.com' });
    for (const bad of [
      null,
      {},
      { site: '' },
      { site: 3 },
      { site: 'a\nb' },
      { site: 'x'.repeat(SITE_MAX_CHARS + 1) },
    ]) {
      expect(listArgs(bad)).toBeNull();
    }
    expect(fillArgs({ id: ' PB_7F3A0000 ' })).toEqual({ id: 'pb_7f3a0000', reason: null });
    expect(fillArgs({ id: 'pb_7f3a0000', reason: ' Open\nthe\tconsole ' })).toEqual({
      id: 'pb_7f3a0000',
      reason: 'Open the console',
    });
    expect(fillArgs({ id: 'pb_7f3a0000', reason: '   ' })).toEqual({ id: 'pb_7f3a0000', reason: null });
    expect(fillArgs({ id: 'pb_7f3a0000', reason: 5 })).toEqual({ id: 'pb_7f3a0000', reason: null });
    const cut = fillArgs({ id: 'pb_7f3a0000', reason: `${'x'.repeat(REASON_MAX_CHARS - 1)}😀tail` })!.reason!;
    expect(cut).toBe('x'.repeat(REASON_MAX_CHARS - 1));
    for (const bad of [null, {}, { id: 'item-uuid' }, { id: 7 }, { id: 'op://v/i/password' }])
      expect(fillArgs(bad)).toBeNull();
  });

  it('asks the host only with a readable argument, a key and an endpoint', async () => {
    const asked: LoginsRequest[] = [];
    const tools = new LoginsTools(CONFIG, {
      ask: (target, request) => {
        expect(target).toEqual(TARGET);
        asked.push(request);
        return Promise.resolve(request.tool === 'list_logins' ? BOARD_LIST : { ok: false, reason: 'denied' });
      },
    });
    expect(await tools.call('list_logins', { site: 'console.example.com' })).toBe(formatListText(BOARD_LIST));
    expect(await tools.call('list_logins', {})).toBe('[]');
    expect(await tools.call('fill_login', { id: 'nope' })).toBe(formatFailureText('not_in_book'));
    expect(await tools.call('fill_login', { id: 'pb_7f3a0000', reason: 'Sign in' })).toBe(formatFailureText('denied'));
    expect(await tools.call('reveal_login', { id: 'pb_7f3a0000' })).toBe(formatFailureText('unavailable'));
    expect(asked).toEqual([
      { tool: 'list_logins', site: 'console.example.com' },
      { tool: 'fill_login', id: 'pb_7f3a0000', reason: 'Sign in' },
    ]);
    const none = new LoginsTools({ endpoint: '', key: '' }, { ask: () => Promise.reject(new Error('never')) });
    expect(await none.call('list_logins', { site: 'x.com' })).toBe(formatFailureText('unavailable'));
    expect(await none.call('fill_login', { id: 'pb_7f3a0000' })).toBe(formatFailureText('unavailable'));
  });

  it('answers a host failure, a wrong shape and a call past the cap without asking again', async () => {
    const throwing = new LoginsTools(CONFIG, { ask: () => Promise.reject(new Error('S3CRET socket text')) });
    expect(await throwing.call('fill_login', { id: 'pb_7f3a0000' })).toBe(formatFailureText('unavailable'));
    const wrong = new LoginsTools(CONFIG, {
      ask: (_t, request): Promise<LoginsAnswer> =>
        Promise.resolve(
          request.tool === 'list_logins' ? { ok: true, filled: ['password'], site: 'x.com', title: 'T' } : BOARD_LIST,
        ),
    });
    expect(await wrong.call('list_logins', { site: 'x.com' })).toBe(formatFailureText('unavailable'));
    expect(await wrong.call('fill_login', { id: 'pb_7f3a0000' })).toBe(formatFailureText('unavailable'));
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => (release = resolve));
    let calls = 0;
    const slow = new LoginsTools(CONFIG, {
      ask: async () => {
        calls += 1;
        await held;
        return { ok: false, reason: 'denied' };
      },
    });
    const pending = Array.from({ length: MAX_CALLS_IN_FLIGHT }, () => slow.call('fill_login', { id: 'pb_7f3a0000' }));
    expect(await slow.call('fill_login', { id: 'pb_7f3a0000' })).toBe(formatFailureText('busy'));
    expect(calls).toBe(MAX_CALLS_IN_FLIGHT);
    release();
    expect(await Promise.all(pending)).toEqual(Array(MAX_CALLS_IN_FLIGHT).fill(formatFailureText('denied')));
  });

  it('answers the MCP methods with the two tools', async () => {
    const tools = new LoginsTools(CONFIG, { ask: () => Promise.resolve(BOARD_LIST) });
    expect(await answerFrame({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }, tools)).toMatchObject({
      result: { serverInfo: { name: 'mlx_logins', version: '1' } },
    });
    expect(await answerFrame({ jsonrpc: '2.0', id: 2, method: 'tools/list' }, tools)).toEqual({
      jsonrpc: '2.0',
      id: 2,
      result: { tools: TOOL_DEFINITIONS },
    });
    expect(
      await answerFrame(
        { jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'list_logins', arguments: { site: 'x.com' } } },
        tools,
      ),
    ).toEqual({
      jsonrpc: '2.0',
      id: 3,
      result: { content: [{ type: 'text', text: formatListText(BOARD_LIST) }], isError: false },
    });
  });
});

describe("the agent's cancel", () => {
  it('aborts the host call of the tools/call it names, which then gets no reply; any other cancel changes nothing', async () => {
    const running = new RunningCalls();
    const signals: AbortSignal[] = [];
    const tools = new LoginsTools(CONFIG, {
      ask: (_target, _request, signal) =>
        new Promise<LoginsAnswer>((resolve) => {
          signals.push(signal!);
          signal!.addEventListener('abort', () => resolve({ ok: false, reason: 'unavailable' }));
        }),
    });
    const fill = (id: number | string) =>
      answerFrame(
        { jsonrpc: '2.0', id, method: 'tools/call', params: { name: 'fill_login', arguments: { id: 'pb_7f3a0000' } } },
        tools,
        running,
      );
    const cancel = (requestId: unknown) =>
      answerFrame({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId } }, tools, running);
    const first = fill(7);
    const second = fill('7');
    await new Promise((resolve) => setImmediate(resolve));
    expect(signals).toHaveLength(2);
    expect(await cancel(8)).toBeNull();
    expect(await cancel(null)).toBeNull();
    expect(signals.map((signal) => signal.aborted)).toEqual([false, false]);
    expect(await cancel(7)).toBeNull();
    expect(signals.map((signal) => signal.aborted)).toEqual([true, false]);
    expect(await first).toBeNull();
    expect(await cancel('7')).toBeNull();
    expect(await second).toBeNull();
    // A call that ended is not running: its id may be used again.
    const answered = new LoginsTools(CONFIG, { ask: () => Promise.resolve({ ok: false, reason: 'denied' }) });
    expect(
      await answerFrame(
        {
          jsonrpc: '2.0',
          id: 7,
          method: 'tools/call',
          params: { name: 'fill_login', arguments: { id: 'pb_7f3a0000' } },
        },
        answered,
        running,
      ),
    ).toMatchObject({ id: 7, result: { content: [{ type: 'text', text: formatFailureText('denied') }] } });
  });
});

describe('the env', () => {
  it('takes a key only when it reads as one', () => {
    expect(readLoginsConfig({ MLX_LOGINS_ENDPOINT: '/s', MLX_LOGINS_KEY: 'short' })).toEqual({
      endpoint: '/s',
      key: '',
    });
    expect(readLoginsConfig({ MLX_LOGINS_KEY: KEY }).key).toBe(KEY);
    expect(readLoginsConfig({})).toEqual({ endpoint: '', key: '' });
  });

  it('scrubs its key, 1Password variables and every token, secret and API key', () => {
    const env: NodeJS.ProcessEnv = {
      MLX_LOGINS_ENDPOINT: 'x',
      MLX_LOGINS_KEY: 'k',
      OP_SERVICE_ACCOUNT_TOKEN: 't',
      OP_CONNECT_HOST: 'h',
      GITHUB_TOKEN: 't',
      PORTATO_GOOGLE_CLIENT_SECRET: 's',
      XAI_API_KEY: 'k',
      PATH: '/bin',
      HOME: '/h',
    };
    scrubEnv(env);
    expect(env).toEqual({ PATH: '/bin', HOME: '/h' });
  });
});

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

describe('mlx_logins over stdio', () => {
  it('starts from the TypeScript source, lists its two tools and, with no host, answers unavailable', async () => {
    const out = await run(
      [
        frame({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } }),
        frame({ jsonrpc: '2.0', method: 'notifications/initialized' }),
        frame({ jsonrpc: '2.0', id: 2, method: 'tools/list' }),
        frame({
          jsonrpc: '2.0',
          id: 3,
          method: 'tools/call',
          params: { name: 'list_logins', arguments: { site: 'x.com' } },
        }),
        'not json\n',
      ],
      { MLX_LOGINS_ENDPOINT: '', MLX_LOGINS_KEY: KEY },
    );
    expect(out.code).toBe(0);
    expect(out.stderr).toBe(STDERR_LINES.badFrame);
    const replies = new Map(out.replies.map((r) => [r.id, r]));
    expect(replies.get(1)!.result).toMatchObject({ serverInfo: { name: 'mlx_logins' } });
    expect(replies.get(2)!.result).toEqual({ tools: JSON.parse(JSON.stringify(TOOL_DEFINITIONS)) });
    expect(replies.get(3)!.result).toEqual({
      content: [{ type: 'text', text: '{"ok":false,"reason":"unavailable"}' }],
      isError: false,
    });
  });
});

describe('mlx_logins source', () => {
  const files = readdirSync(LOGINS_DIR, { recursive: true })
    .map(String)
    .filter((f) => f.endsWith('.ts'));

  it('writes only fixed stderr lines and never names console or the clipboard', () => {
    for (const line of Object.values(STDERR_LINES)) expect(line.startsWith('mlx_logins: ')).toBe(true);
    for (const file of files) {
      const text = readFileSync(join(LOGINS_DIR, file), 'utf8');
      const consoleCall = text
        .split('console.')
        .slice(1)
        .some((rest) => !rest.startsWith('example.com'));
      expect([file, consoleCall, text.includes('clipboard')]).toEqual([file, false, false]);
    }
  });

  it('imports only node: built-ins and its own folder; the one type it names from outside is erased', () => {
    for (const file of files) {
      const text = readFileSync(join(LOGINS_DIR, file), 'utf8');
      for (const line of text.split('\n')) {
        if (line.indexOf(" from '") === -1 && !line.startsWith('} from ')) continue;
        const start = line.indexOf("'") + 1;
        const spec = line.slice(start, line.indexOf("'", start));
        const own = spec.startsWith('./') || spec.startsWith('node:');
        const typeOnly = line.startsWith('import type ') && spec === '../../onepassword/peek-types.js';
        expect([file, spec, own || typeOnly]).toEqual([file, spec, true]);
      }
    }
  });

  it('loads only its own files from the server entry', () => {
    const loaded = new Set<string>();
    const visit = (file: string): void => {
      if (loaded.has(file)) return;
      loaded.add(file);
      const text = readFileSync(join(LOGINS_DIR, file), 'utf8');
      for (const line of text.split('\n')) {
        const at = line.indexOf("from './");
        if (at === -1) continue;
        const spec = line.slice(at + "from './".length, line.indexOf("'", at + 6));
        visit(spec.endsWith('.js') ? `${spec.slice(0, -3)}.ts` : spec);
      }
    };
    visit('server.ts');
    expect([...loaded].sort()).toEqual([
      'broker-client.ts',
      'broker-wire.ts',
      'mcp.ts',
      'result-text.ts',
      'server.ts',
      'tools.ts',
    ]);
  });
});
