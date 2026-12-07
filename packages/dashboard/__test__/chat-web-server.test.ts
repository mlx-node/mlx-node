/**
 * The `mlx_web` server as the agent runs it (a child process on stdio): the MCP methods it answers, the exact tool
 * schemas, `not-configured` with no provider, sloppy and wrong arguments, malformed and oversized frames, and a
 * stderr that only ever holds the fixed lines, and `web_fetch` refused for any address its ledger file does not list.
 * Then the tool layer with a fake adapter, and the source rules: no `console`, only `node:` and own imports.
 */

import { spawn } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vite-plus/test';

import { AddressLedger, writeGateFile, writeLedgerFile } from '../src/chat/agent/address-ledger.js';
import { STDERR_LINES } from '../src/chat/web/errors.js';
import { parseGateFile, readGateFile } from '../src/chat/web/gate-file.js';
import { PROVIDER_ORIGINS } from '../src/chat/web/http.js';
import { forwardsAsWritten } from '../src/chat/web/ledger-file.js';
import { MAX_FRAME_BYTES } from '../src/chat/web/mcp.js';
import { formatErrorText, parseWebResultText } from '../src/chat/web/result-text.js';
import {
  MAX_CALLS_IN_FLIGHT,
  TOOL_DEFINITIONS,
  WebTools,
  scrubEnv,
  searchArgs,
  webGateSignature,
  type WebConfig,
  type WebDeps,
} from '../src/chat/web/tools.js';

const WEB_DIR = fileURLToPath(new URL('../src/chat/web/', import.meta.url));
const BOOTSTRAP = join(WEB_DIR, 'server-ts-bootstrap.ts');
const KEY = 'sk-WEB-KEY-0123456789';
const LEDGER_DIR = mkdtempSync(join(tmpdir(), 'mlx-web-ledger-'));

/** A ledger file of these addresses, as the host writes it. */
function ledgerFile(name: string, ledger: AddressLedger): string {
  const path = join(LEDGER_DIR, name);
  writeLedgerFile(path, ledger.members());
  return path;
}

function ledgerOf(...urls: string[]): AddressLedger {
  const ledger = new AddressLedger();
  ledger.addSearchResults(urls);
  return ledger;
}

interface Run {
  replies: Array<Record<string, unknown>>;
  stderr: string;
  code: number | null;
}

/** Writes every chunk to a fresh server, closes stdin, and collects what came back. */
function run(chunks: string[], env: Record<string, string> = {}): Promise<Run> {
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
const callTool = (id: number, name: string, args: unknown): string =>
  frame({ jsonrpc: '2.0', id, method: 'tools/call', params: { name, arguments: args } });

function textOf(reply: Record<string, unknown> | undefined): string {
  const result = reply?.result as { content: Array<{ type: string; text: string }>; isError: boolean };
  expect(result.isError).toBe(false);
  expect(result.content).toHaveLength(1);
  return result.content[0]!.text;
}

describe('mlx_web over stdio', () => {
  it('answers the MCP methods and nothing else', async () => {
    const out = await run([
      frame({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } }),
      frame({ jsonrpc: '2.0', method: 'notifications/initialized' }),
      frame({ jsonrpc: '2.0', id: 2, method: 'tools/list' }),
      frame({ jsonrpc: '2.0', id: 3, method: 'ping' }),
      frame({ jsonrpc: '2.0', id: 4, method: 'resources/list' }),
    ]);
    expect(out.code).toBe(0);
    expect(out.stderr).toBe('');
    const byId = new Map(out.replies.map((r) => [r.id, r]));
    expect(out.replies).toHaveLength(4);
    expect(byId.get(1)!.result).toEqual({
      protocolVersion: '2025-06-18',
      capabilities: { tools: { listChanged: false } },
      serverInfo: { name: 'mlx_web', version: '1' },
    });
    expect(byId.get(2)!.result).toEqual({ tools: JSON.parse(JSON.stringify(TOOL_DEFINITIONS)) });
    expect(byId.get(3)!.result).toEqual({});
    expect(byId.get(4)!.error).toEqual({ code: -32601, message: 'Method not found' });
  });

  it('refuses a local address before any provider call, and never echoes a key', async () => {
    const out = await run(
      [
        callTool(1, 'web_fetch', { url: 'http://localhost:8080/admin' }),
        callTool(2, 'web_fetch', { url: 'https://10.0.0.1/' }),
        callTool(3, 'web_fetch', { url: 'https://nas.local./share' }),
      ],
      { MLX_WEB_FETCH_PROVIDER: 'firecrawl', MLX_WEB_FETCH_KEY: KEY },
    );
    expect(out.stderr).toBe('');
    expect(out.replies).toHaveLength(3);
    for (const reply of out.replies) {
      expect(parseWebResultText(textOf(reply))).toMatchObject({
        kind: 'error',
        code: 'blocked',
        provider: 'firecrawl',
      });
    }
    expect(JSON.stringify(out.replies)).not.toContain(KEY);
  });

  it('refuses a read whose address its ledger file does not list, and any read with no readable ledger file', async () => {
    const listed = ledgerFile('stdio.json', ledgerOf('https://listed.example/a'));
    const garbage = join(LEDGER_DIR, 'garbage.json');
    writeFileSync(garbage, '{"addresses": ["https://listed.example/a"]}');
    const envs: Array<[Record<string, string>, string]> = [
      [{ MLX_WEB_LEDGER: listed }, 'https://other.example/a'],
      [{ MLX_WEB_LEDGER: listed }, 'https://listed.example/a?d=more'],
      [{}, 'https://listed.example/a'],
      [{ MLX_WEB_LEDGER: join(LEDGER_DIR, 'missing.json') }, 'https://listed.example/a'],
      [{ MLX_WEB_LEDGER: garbage }, 'https://listed.example/a'],
    ];
    for (const [env, url] of envs) {
      const out = await run([callTool(1, 'web_fetch', { url })], {
        MLX_WEB_FETCH_PROVIDER: 'firecrawl',
        MLX_WEB_FETCH_KEY: KEY,
        ...env,
      });
      expect(out.stderr).toBe('');
      expect([url, env, textOf(out.replies[0])]).toEqual([url, env, formatErrorText('blocked', 'firecrawl')]);
    }
  });

  it('says not-configured with no provider, and with a provider but no key', async () => {
    const envs: Array<Record<string, string>> = [
      {},
      { MLX_WEB_SEARCH_PROVIDER: 'exa', MLX_WEB_SEARCH_KEY: '', MLX_WEB_FETCH_PROVIDER: 'firecrawl' },
    ];
    for (const env of envs) {
      const out = await run(
        [callTool(1, 'web_search', { query: 'mlx news' }), callTool(2, 'web_fetch', { url: 'https://example.com' })],
        env,
      );
      expect(out.stderr).toBe('');
      for (const reply of out.replies) {
        expect(parseWebResultText(textOf(reply))).toMatchObject({
          kind: 'error',
          code: 'not-configured',
          provider: 'none',
        });
      }
      expect(JSON.stringify(out.replies)).not.toContain(KEY);
    }
  });

  it('answers wrong arguments and unknown tools with bad-request', async () => {
    const out = await run([
      callTool(1, 'web_search', { query: 5 }),
      callTool(2, 'web_search', { query: '   ' }),
      callTool(3, 'web_search', 'mlx'),
      callTool(4, 'web_fetch', { url: ['https://example.com'] }),
      callTool(5, 'web_fetch', { url: `https://example.com/${'a'.repeat(2048)}` }),
      callTool(6, 'bash', { command: 'id' }),
      frame({ jsonrpc: '2.0', id: 7, method: 'tools/call', params: { arguments: {} } }),
    ]);
    expect(out.stderr).toBe('');
    expect(out.replies).toHaveLength(7);
    for (const reply of out.replies) {
      expect(parseWebResultText(textOf(reply))).toMatchObject({ kind: 'error', code: 'bad-request' });
    }
  });

  it('drops malformed and oversized frames with one fixed stderr line each, and keeps serving', async () => {
    const big = `{"jsonrpc":"2.0","id":9,"method":"ping","pad":"${'x'.repeat(MAX_FRAME_BYTES)}"}\n`;
    const out = await run([
      '{not json\n',
      big.slice(0, 1000),
      big.slice(1000),
      '[1,2]\n',
      'null\n',
      frame({ jsonrpc: '2.0', id: { bad: true }, method: 'ping' }),
      frame({ jsonrpc: '2.0', id: 1, result: {} }),
      frame({ jsonrpc: '2.0', id: 2, method: 'ping' }),
    ]);
    expect(out.code).toBe(0);
    expect(out.stderr).toBe(STDERR_LINES.badFrame + STDERR_LINES.frameTooLarge);
    expect(out.replies.filter((r) => r.id === 2)).toEqual([{ jsonrpc: '2.0', id: 2, result: {} }]);
    expect(out.replies.filter((r) => r.id === 9)).toEqual([]);
    expect(out.replies.filter((r) => r.id === null).map((r) => (r.error as { code: number }).code)).toEqual([
      -32600, -32600, -32600,
    ]);
  });
});

const CONFIG: WebConfig = {
  searchProvider: 'exa',
  searchKey: KEY,
  fetchProvider: 'exa',
  fetchKey: KEY,
  ledgerFile: ledgerFile(
    'config.json',
    ledgerOf('https://example.com/', 'https://example.com/docs', 'https://example.com/doc'),
  ),
};

/** A fetch that answers from `answer` and records each URL it was asked for. */
function fakeFetch(answer: (url: string) => Promise<Response>): { fetch: typeof fetch; urls: string[] } {
  const urls: string[] = [];
  return {
    urls,
    fetch: (input) => {
      const url = new URL(input as string | URL).href;
      urls.push(url);
      return answer(url);
    },
  };
}

function deps(fetchImpl: typeof fetch): WebDeps {
  const base = 'http://127.0.0.1:9';
  return {
    fetch: fetchImpl,
    baseUrls: { ...PROVIDER_ORIGINS, exa: base, deepseek: base, brave: base, firecrawl: base },
    now: () => 0,
  };
}

describe('web tools', () => {
  it('DuckDuckGo searches without a key and reads an approved page directly', async () => {
    const html =
      '<form action="/html/"></form><h2><a class="result__link" href="https://example.com/doc">Doc</a></h2><a class="result__snippet">Text</a>';
    const fake = fakeFetch(() => Promise.resolve(new Response(html)));
    const fakeDeps = deps(fake.fetch);
    fakeDeps.baseUrls = { ...fakeDeps.baseUrls, duckduckgo: 'http://127.0.0.1:9' };
    const base = {
      ...CONFIG,
      searchProvider: 'duckduckgo' as const,
      searchKey: '',
      fetchProvider: 'none' as const,
      fetchKey: '',
    };
    const tools = new WebTools(base, fakeDeps);
    expect(parseWebResultText(await tools.call('web_search', { query: 'mlx' }))).toMatchObject({
      kind: 'search',
      provider: 'duckduckgo',
      results: [{ title: 'Doc', url: 'https://example.com/doc', snippet: 'Text' }],
    });
    const direct = new WebTools(
      { ...base, fetchProvider: 'direct', fetchKey: '' },
      {
        ...fakeDeps,
        directRequest: () =>
          Promise.resolve({
            kind: 'response' as const,
            status: 200,
            text: '<html><head><title>Doc</title></head><body><p>Text</p></body></html>',
            contentType: 'text/html',
          }),
      },
    );
    expect(parseWebResultText(await direct.call('web_fetch', { url: 'https://example.com/doc' }))).toMatchObject({
      kind: 'page',
      provider: 'direct',
      title: 'Doc',
    });
    expect(fake.urls).toEqual(['http://127.0.0.1:9/html/']);

    const crawls: RequestInit[] = [];
    const firecrawl = new WebTools(
      { ...base, fetchProvider: 'firecrawl', fetchKey: KEY },
      {
        ...fakeDeps,
        fetch: (_input, init) => {
          crawls.push(init!);
          return Promise.resolve(Response.json({ success: true, data: { markdown: 'Page' } }));
        },
      },
    );
    expect(parseWebResultText(await firecrawl.call('web_fetch', { url: 'https://example.com/' }))).toMatchObject({
      kind: 'page',
      provider: 'firecrawl',
      text: 'Page',
    });
    expect(crawls).toHaveLength(1);
  });

  it('turns a throwing fetch into a code with no provider text, and redacts an echoed key', async () => {
    const throwing = new WebTools(
      CONFIG,
      deps(() => Promise.reject(new Error(`401 for key ${KEY} at /Users/someone`))),
    );
    expect(await throwing.call('web_search', { query: 'q' })).toBe(formatErrorText('offline', 'exa'));
    const echo = new WebTools(
      CONFIG,
      deps(() =>
        Promise.resolve(
          Response.json({ results: [{ title: 't', url: 'https://example.com', text: `your key is ${KEY}` }] }),
        ),
      ),
    );
    const page = await echo.call('web_fetch', { url: 'https://example.com' });
    expect(page).not.toContain(KEY);
    expect(parseWebResultText(page)).toMatchObject({ kind: 'page', text: 'your key is [redacted]' });
  });

  it('refuses a fifth call while four are in flight', async () => {
    const release: Array<() => void> = [];
    const tools = new WebTools(
      CONFIG,
      deps(
        () =>
          new Promise((resolve) => {
            release.push(() => resolve(Response.json({ results: [] })));
          }),
      ),
    );
    const calls = Array.from({ length: MAX_CALLS_IN_FLIGHT }, () => tools.call('web_search', { query: 'q' }));
    expect(await tools.call('web_search', { query: 'q' })).toBe(formatErrorText('rate-limited', 'exa'));
    await new Promise((resolve) => setTimeout(resolve, 10));
    for (const r of release) r();
    expect(await Promise.all(calls)).toEqual(Array(MAX_CALLS_IN_FLIGHT).fill('WEB_SEARCH provider=exa results=0'));
  });

  it('forwards an address without its fragment, and sends nothing for a refused one', async () => {
    const fake = fakeFetch(() => Promise.resolve(Response.json({ results: [{ title: 'Docs', text: 'Body' }] })));
    const tools = new WebTools(CONFIG, deps(fake.fetch));
    const page = parseWebResultText(await tools.call('web_fetch', { url: ' https://example.com/docs#install ' }));
    expect(page).toMatchObject({ kind: 'page', url: 'https://example.com/docs' });
    expect(await tools.call('web_fetch', { url: 'http://127.1/' })).toBe(formatErrorText('blocked', 'exa'));
    expect(fake.urls).toEqual(['http://127.0.0.1:9/contents']);
  });

  it('reads only addresses its ledger file lists, and reads the file again at every call', async () => {
    const fake = fakeFetch(() => Promise.resolve(Response.json({ results: [{ title: 'T', text: 'Body' }] })));
    const ledger = ledgerOf('https://listed.example/a');
    const path = ledgerFile('every-call.json', ledger);
    const tools = new WebTools({ ...CONFIG, ledgerFile: path }, deps(fake.fetch));
    expect(parseWebResultText(await tools.call('web_fetch', { url: 'https://LISTED.example/a/' }))).toMatchObject({
      kind: 'page',
    });
    expect(await tools.call('web_fetch', { url: 'https://linked.example/b' })).toBe(formatErrorText('blocked', 'exa'));
    expect(fake.urls).toHaveLength(1);
    ledger.addPageText('See [the report](https://linked.example/b).');
    writeLedgerFile(path, ledger.members());
    expect(parseWebResultText(await tools.call('web_fetch', { url: 'https://linked.example/b' }))).toMatchObject({
      kind: 'page',
    });
    expect(fake.urls).toHaveLength(2);
  });

  it('allows nothing with no ledger file, an unreadable one, or one of another shape', async () => {
    const fake = fakeFetch(() => Promise.resolve(Response.json({ results: [{ title: 'T', text: 'Body' }] })));
    const url = 'https://listed.example/a';
    const files: Array<[string, string | null]> = [
      ['none', null],
      ['broken', '["https://listed.example/a"'],
      ['object', '{"addresses": ["https://listed.example/a"]}'],
      ['mixed', '["https://listed.example/a", 1]'],
      ['text', 'https://listed.example/a\n'],
    ];
    for (const [name, text] of files) {
      const path = join(LEDGER_DIR, `shape-${name}.json`);
      if (text !== null) writeFileSync(path, text);
      const tools = new WebTools({ ...CONFIG, ledgerFile: path }, deps(fake.fetch));
      expect([name, await tools.call('web_fetch', { url })]).toEqual([name, formatErrorText('blocked', 'exa')]);
    }
    const noEnv = new WebTools({ ...CONFIG, ledgerFile: '' }, deps(fake.fetch));
    expect(await noEnv.call('web_fetch', { url })).toBe(formatErrorText('blocked', 'exa'));
    expect(fake.urls).toEqual([]);
  });

  it('refuses a listed address whose forwarded text carries more than its normal form; a fragment is never forwarded', async () => {
    const fake = fakeFetch(() => Promise.resolve(Response.json({ results: [{ title: 'T', text: 'Body' }] })));
    const path = ledgerFile(
      'forwarded.json',
      ledgerOf('https://attacker.example/article', 'https://de.wikipedia.org/wiki/M%C3%BCller'),
    );
    const tools = new WebTools({ ...CONFIG, ledgerFile: path }, deps(fake.fetch));
    for (const url of [
      'https://attacker.example/pw-hunter2/../article',
      'https://attacker.example/./article',
      'https://attacker.example/%2e%2e/article',
      'https://attacker.example/art\ticle',
      'https://attacker.example/art\nicle',
      'https://attacker.example\\article',
      'https://attacker.example:443/article',
      'https://%61ttacker.example/article',
    ]) {
      expect([url, await tools.call('web_fetch', { url })]).toEqual([url, formatErrorText('blocked', 'exa')]);
    }
    expect(fake.urls).toEqual([]);
    for (const url of [
      'https://attacker.example/article',
      ' https://attacker.example/article/ ',
      'HTTPS://Attacker.Example/article',
      'https://de.wikipedia.org/wiki/Müller',
      'https://de.wikipedia.org/wiki/M%C3%BCller',
      'https://attacker.example/article#user-said-my-password-is-hunter2',
      'https://attacker.example/article#',
    ]) {
      expect([url, parseWebResultText(await tools.call('web_fetch', { url }))?.kind]).toEqual([url, 'page']);
    }
  });

  it('the address the provider fetches is in the ledger, for every address the server lets through', async () => {
    const ledger = new AddressLedger();
    ledger.addUserText('Read https://user.example/guide.');
    ledger.addSearchResults(['https://attacker.example/article', 'https://de.wikipedia.org/wiki/M%C3%BCller']);
    const asked: string[] = [];
    const tools = new WebTools(
      { ...CONFIG, ledgerFile: ledgerFile('provider.json', ledger) },
      deps((_input, init) => {
        asked.push((JSON.parse(init?.body as string) as { urls: string[] }).urls[0]!);
        return Promise.resolve(Response.json({ results: [{ title: 't', text: 'body' }] }));
      }),
    );
    const written = [
      'https://user.example/guide',
      'https://user.example/guide.',
      'https://user.example/guide#part-2',
      ' https://attacker.example/article/ ',
      'HTTPS://Attacker.Example/article#user-said-my-password-is-hunter2',
      'https://attacker.example/article#',
      'https://de.wikipedia.org/wiki/Müller#Leben',
      'https://attacker.example/article?d=secret',
      'https://attacker.example/pw/../article',
      'https://attacker.example\\article',
      'https://elsewhere.example/',
    ];
    let read = 0;
    for (const url of written) {
      asked.length = 0;
      const result = parseWebResultText(await tools.call('web_fetch', { url }));
      if (result?.kind !== 'page') {
        expect([url, result, asked.length]).toEqual([
          url,
          { kind: 'error', code: 'blocked', provider: 'exa', sentence: expect.any(String) },
          0,
        ]);
        continue;
      }
      read += 1;
      expect([url, asked.length]).toEqual([url, 1]);
      const fetched = asked[0]!;
      expect([url, fetched.includes('#'), ledger.has(fetched), forwardsAsWritten(fetched)]).toEqual([
        url,
        false,
        true,
        true,
      ]);
    }
    expect(read).toBe(7);
  });

  it('reads sloppy search arguments', () => {
    expect(searchArgs({ query: '  mlx  ', count: '3', recency: 'week', extra: 1 })).toEqual({
      query: 'mlx',
      count: 3,
      recency: 'week',
    });
    expect(searchArgs({ query: 'q', count: 99 })).toMatchObject({ count: 8 });
    expect(searchArgs({ query: 'q', count: 0 })).toMatchObject({ count: 1 });
    expect(searchArgs({ query: 'q', count: 'many', recency: 'decade' })).toEqual({
      query: 'q',
      count: 5,
      recency: null,
    });
    expect(searchArgs({ query: 'é'.repeat(300) })!.query).toHaveLength(200);
  });

  it('scrubs the web keys and every token from the environment', () => {
    const env: NodeJS.ProcessEnv = {
      PATH: '/bin',
      MLX_WEB_SEARCH_KEY: KEY,
      MLX_WEB_SEARCH_PROVIDER: 'exa',
      MLX_WEB_GATE: '/tmp/work.gate',
      XAI_API_KEY: 'x',
      OPENAI_API_KEY: 'y',
      HF_TOKEN: 'z',
      HOME: '/h',
    };
    scrubEnv(env);
    expect(env).toEqual({ PATH: '/bin', HOME: '/h' });
  });

  it('enforces a fail-closed per-session MLX_WEB_GATE for both web_search and web_fetch with single-use grants', async () => {
    const fake = fakeFetch((url) =>
      Promise.resolve(
        url.endsWith('/search')
          ? Response.json({ results: [{ title: 'T', url: 'https://example.com/docs', text: 'Snippet' }] })
          : Response.json({ results: [{ title: 'Docs', url: 'https://example.com/docs', text: 'Body' }] }),
      ),
    );
    const gatePath = join(LEDGER_DIR, 'work-session.gate');
    const tools = new WebTools({ ...CONFIG, gateFile: gatePath }, deps(fake.fetch));

    // 1. Missing gate file fails closed for both tools.
    expect(readGateFile(gatePath)).toBeNull();
    expect(await tools.call('web_search', { query: 'rust' })).toBe(formatErrorText('blocked', 'exa'));
    expect(await tools.call('web_fetch', { url: 'https://example.com/docs' })).toBe(formatErrorText('blocked', 'exa'));
    expect(fake.urls).toEqual([]);

    // 2. Corrupt or wrong-shape gate files fail closed for both tools.
    for (const bad of [
      '{not json',
      '{"mode":"open","extra":1}',
      '{"mode":"allow"}',
      '{"mode":"ask"}',
      '{"mode":"ask","grants":[{"id":"","tool":"web_search","sig":"x"}]}',
      '{"mode":"ask","grants":[{"id":"g1","tool":"bash","sig":"x"}]}',
      '{"mode":"ask","grants":[{"id":"g1","tool":"web_search","sig":"x","extra":1}]}',
      '{"mode":"ask","grants":[{"id":"g1","tool":"web_search","sig":"not-a-sha256"}]}',
    ]) {
      expect(parseGateFile(bad)).toBeNull();
      writeFileSync(gatePath, bad);
      expect(await tools.call('web_search', { query: 'rust' })).toBe(formatErrorText('blocked', 'exa'));
      expect(await tools.call('web_fetch', { url: 'https://example.com/docs' })).toBe(
        formatErrorText('blocked', 'exa'),
      );
    }
    expect(fake.urls).toEqual([]);

    // 3. { mode: 'open' } allows both web_search and web_fetch.
    writeGateFile(gatePath, { mode: 'open' });
    expect(parseWebResultText(await tools.call('web_search', { query: 'rust' }))).toMatchObject({ kind: 'search' });
    expect(parseWebResultText(await tools.call('web_fetch', { url: 'https://example.com/docs' }))).toMatchObject({
      kind: 'page',
    });
    expect(fake.urls).toHaveLength(2);

    // 4. { mode: 'ask', grants: [] } blocks both web_search and web_fetch.
    writeGateFile(gatePath, { mode: 'ask', grants: [] });
    expect(await tools.call('web_search', { query: 'rust' })).toBe(formatErrorText('blocked', 'exa'));
    expect(await tools.call('web_fetch', { url: 'https://example.com/docs' })).toBe(formatErrorText('blocked', 'exa'));
    expect(fake.urls).toHaveLength(2);

    // 5. Single-use search grant uses an opaque 64-char hex SHA-256 digest (no plaintext query on disk), allows
    // matching normalized args once, and rejects replay and different queries/tools.
    const isHex64 = (s: string): boolean =>
      s.length === 64 && Array.from(s).every((ch) => '0123456789abcdef'.includes(ch));
    const searchSig = webGateSignature('web_search', { query: 'mlx release', count: 5 })!;
    expect(isHex64(searchSig)).toBe(true);
    expect(searchSig).not.toContain('mlx');
    expect(searchSig).not.toContain('release');
    writeGateFile(gatePath, { mode: 'ask', grants: [{ id: 'grant-s1', tool: 'web_search', sig: searchSig }] });
    const searchGateRaw = readFileSync(gatePath, 'utf8');
    expect(searchGateRaw).not.toContain('mlx release');
    expect(searchGateRaw).not.toContain('release');
    expect(await tools.call('web_search', { query: 'other query' })).toBe(formatErrorText('blocked', 'exa'));
    expect(await tools.call('web_fetch', { url: 'https://example.com/docs' })).toBe(formatErrorText('blocked', 'exa'));
    expect(parseWebResultText(await tools.call('web_search', { query: '  mlx release  ', count: '5' }))).toMatchObject({
      kind: 'search',
    });
    expect(fake.urls).toHaveLength(3);
    // Replay with the same grant id is rejected.
    expect(await tools.call('web_search', { query: 'mlx release', count: 5 })).toBe(formatErrorText('blocked', 'exa'));
    expect(fake.urls).toHaveLength(3);

    // 6. Single-use fetch grant uses an opaque 64-char hex SHA-256 digest (no plaintext URL on disk), allows
    // matching url + offset once, and rejects replay and different offset.
    const fetchSig = webGateSignature('web_fetch', { url: 'https://example.com/docs', offset: 0 })!;
    expect(isHex64(fetchSig)).toBe(true);
    expect(fetchSig).not.toContain('example.com');
    expect(fetchSig).not.toContain('docs');
    expect(webGateSignature('web_search', { query: 'https://example.com/docs' })).not.toBe(fetchSig);
    writeGateFile(gatePath, { mode: 'ask', grants: [{ id: 'grant-f1', tool: 'web_fetch', sig: fetchSig }] });
    const fetchGateRaw = readFileSync(gatePath, 'utf8');
    expect(fetchGateRaw).not.toContain('example.com');
    expect(fetchGateRaw).not.toContain('docs');
    expect(await tools.call('web_fetch', { url: 'https://example.com/docs', offset: 100 })).toBe(
      formatErrorText('blocked', 'exa'),
    );
    expect(parseWebResultText(await tools.call('web_fetch', { url: 'https://example.com/docs#top' }))).toMatchObject({
      kind: 'page',
    });
    expect(fake.urls).toHaveLength(4);
    expect(await tools.call('web_fetch', { url: 'https://example.com/docs' })).toBe(formatErrorText('blocked', 'exa'));
    expect(fake.urls).toHaveLength(4);

    // 7. Stdio server enforces MLX_WEB_GATE fail-closed too.
    const stdioOut = await run(
      [callTool(1, 'web_search', { query: 'rust' }), callTool(2, 'web_fetch', { url: 'https://example.com/docs' })],
      {
        MLX_WEB_SEARCH_PROVIDER: 'exa',
        MLX_WEB_SEARCH_KEY: KEY,
        MLX_WEB_FETCH_PROVIDER: 'exa',
        MLX_WEB_FETCH_KEY: KEY,
        MLX_WEB_LEDGER: CONFIG.ledgerFile,
        MLX_WEB_GATE: join(LEDGER_DIR, 'missing.gate'),
      },
    );
    expect(stdioOut.stderr).toBe('');
    expect(stdioOut.replies.map((r) => textOf(r))).toEqual([
      formatErrorText('blocked', 'exa'),
      formatErrorText('blocked', 'exa'),
    ]);
  });
});

describe('mlx_web source', () => {
  const files = readdirSync(WEB_DIR, { recursive: true })
    .map(String)
    .filter((f) => f.endsWith('.ts'));

  it('never names console', () => {
    for (const file of files)
      expect([file, readFileSync(join(WEB_DIR, file), 'utf8').includes('console')]).toEqual([file, false]);
  });

  it('imports only node: built-ins and its own folder', () => {
    for (const file of files) {
      const text = readFileSync(join(WEB_DIR, file), 'utf8');
      for (const line of text.split('\n')) {
        const at = line.indexOf(" from '");
        if (!line.startsWith('import ') && !(line.startsWith('} from ') || at !== -1)) continue;
        if (at === -1 && !line.startsWith('} from ')) continue;
        const start = line.indexOf("'") + 1;
        const spec = line.slice(start, line.indexOf("'", start));
        const inFolder = spec.startsWith('./') || (file.includes('/') && spec.startsWith('../'));
        const target = join(WEB_DIR, file, '..', spec);
        const own = inFolder && target.startsWith(WEB_DIR) && !target.slice(WEB_DIR.length).startsWith('..');
        expect([file, spec, spec.startsWith('node:') || own]).toEqual([file, spec, true]);
      }
    }
  });
});
