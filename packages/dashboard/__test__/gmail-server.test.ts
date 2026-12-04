/**
 * The `mlx_gmail` server as the agent runs it (a child process on stdio) against a fake Gmail on 127.0.0.1: the MCP
 * methods, the three tools (draft makes no Google call), the token read from its file at each call, 401 and a missing
 * token, one retry after a 429, a stderr that only ever holds the fixed lines, and the source rules.
 */

import { spawn } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test';

import { GMAIL_ORIGIN } from '../src/chat/gmail/http.js';
import { formatDraftText, parseGmailResultText } from '../src/chat/gmail/result-text.js';
import { readTokenFile, removeTokenFile, writeTokenFile } from '../src/chat/gmail/token-file.js';
import { readGmailConfig, scrubEnv, TOOL_DEFINITIONS } from '../src/chat/gmail/tools.js';

const GMAIL_DIR = fileURLToPath(new URL('../src/chat/gmail/', import.meta.url));
const BOOTSTRAP = join(GMAIL_DIR, 'server-ts-bootstrap.ts');
const DIR = mkdtempSync(join(tmpdir(), 'mlx-gmail-server-'));
const TOKEN = 'ya29.access-token-0123456789';

const b64 = (text: string): string => Buffer.from(text, 'utf8').toString('base64url');

interface Hit {
  path: string;
  auth: string | undefined;
}

const hits: Hit[] = [];
let throttleOnce = false;
let base = '';
const server = createServer((req: IncomingMessage, res: ServerResponse) => {
  const url = new URL(req.url ?? '/', 'http://127.0.0.1');
  hits.push({ path: `${url.pathname}${url.search}`, auth: req.headers.authorization });
  const json = (status: number, body: unknown, headers: Record<string, string> = {}): void => {
    res.writeHead(status, { 'Content-Type': 'application/json', ...headers });
    res.end(JSON.stringify(body));
  };
  if (req.headers.authorization !== `Bearer ${TOKEN}`) return json(401, { error: { message: 'Invalid Credentials' } });
  if (url.pathname === '/gmail/v1/users/me/messages') {
    if (throttleOnce) {
      throttleOnce = false;
      return json(429, { error: 'slow down' }, { 'Retry-After': '0' });
    }
    return json(200, {
      messages: [
        { id: 'm1', threadId: 't1' },
        { id: 'm2', threadId: 't2' },
      ],
    });
  }
  if (url.pathname.startsWith('/gmail/v1/users/me/messages/')) {
    const id = url.pathname.slice('/gmail/v1/users/me/messages/'.length);
    return json(200, {
      id,
      threadId: id === 'm1' ? 't1' : 't2',
      labelIds: id === 'm1' ? ['INBOX', 'UNREAD'] : ['INBOX'],
      snippet: 'Does Thursday work? It&#39;s fine',
      internalDate: '1764770520000',
      payload: {
        headers: [
          { name: 'From', value: 'Sam Ortiz <sam@example.com>' },
          { name: 'To', value: 'dana@example.com' },
          { name: 'Subject', value: `Design review ${id}` },
        ],
      },
    });
  }
  if (url.pathname === '/gmail/v1/users/me/threads/t1') {
    return json(200, {
      id: 't1',
      messages: [
        {
          id: 'm1',
          internalDate: '1764770520000',
          payload: {
            mimeType: 'text/plain',
            headers: [
              { name: 'From', value: 'Sam Ortiz <sam@example.com>' },
              { name: 'To', value: 'dana@example.com' },
              { name: 'Subject', value: 'Design review' },
            ],
            body: { data: b64('Does Thursday work?\n\nOn Mon, Dana wrote:\n> old') },
          },
        },
      ],
    });
  }
  return json(404, { error: { message: 'Not Found' } });
});

beforeAll(async () => {
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (address === null || typeof address === 'string') throw new Error('no port');
  base = `http://127.0.0.1:${address.port}`;
});

afterAll(async () => {
  server.closeAllConnections();
  await new Promise<void>((resolve) => server.close(() => resolve()));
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
const callTool = (id: number, name: string, args: unknown): string =>
  frame({ jsonrpc: '2.0', id, method: 'tools/call', params: { name, arguments: args } });

function textOf(reply: Record<string, unknown> | undefined): string {
  const result = reply?.result as { content: Array<{ type: string; text: string }>; isError: boolean };
  expect(result.isError).toBe(false);
  return result.content[0]!.text;
}

function byId(out: Run): Map<unknown, Record<string, unknown>> {
  return new Map(out.replies.map((r) => [r.id, r]));
}

describe('mlx_gmail over stdio', () => {
  it('answers the MCP methods with the three tools and no send tool', async () => {
    const out = await run(
      [
        frame({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } }),
        frame({ jsonrpc: '2.0', method: 'notifications/initialized' }),
        frame({ jsonrpc: '2.0', id: 2, method: 'tools/list' }),
        frame({ jsonrpc: '2.0', id: 3, method: 'resources/list' }),
      ],
      {},
    );
    expect(out.code).toBe(0);
    expect(out.stderr).toBe('');
    const replies = byId(out);
    expect(replies.get(1)!.result).toMatchObject({ serverInfo: { name: 'mlx_gmail', version: '1' } });
    const tools = (replies.get(2)!.result as { tools: Array<{ name: string }> }).tools;
    expect(tools.map((t) => t.name)).toEqual(['gmail_search', 'gmail_read', 'gmail_draft']);
    expect(replies.get(2)!.result).toEqual({ tools: JSON.parse(JSON.stringify(TOOL_DEFINITIONS)) });
    expect(replies.get(3)!.error).toEqual({ code: -32601, message: 'Method not found' });
  });

  it('searches, reads and drafts against a fake Gmail, reading the token file at each call', async () => {
    const tokenFile = join(DIR, 'search-token');
    await writeTokenFile(tokenFile, TOKEN);
    hits.length = 0;
    const out = await run(
      [
        callTool(1, 'gmail_search', { query: 'is:unread', max: '50' }),
        callTool(2, 'gmail_read', { threadId: 't1' }),
        callTool(3, 'gmail_draft', {
          to: 'sam@example.com',
          subject: 'Re: Design review',
          body: 'Thursday works.',
          threadId: 't1',
        }),
        callTool(4, 'gmail_send', { to: 'x@y.com' }),
      ],
      { MLX_GMAIL_TOKEN_FILE: tokenFile, MLX_GMAIL_API_BASE: base },
    );
    expect(out.stderr).toBe('');
    const replies = byId(out);
    const search = parseGmailResultText(textOf(replies.get(1)));
    expect(search).toMatchObject({
      kind: 'search',
      query: 'is:unread',
      results: [
        {
          id: 'm1',
          threadId: 't1',
          unread: true,
          from: 'Sam Ortiz <sam@example.com>',
          subject: 'Design review m1',
          snippet: "Does Thursday work? It's fine",
        },
        { id: 'm2', threadId: 't2', unread: false },
      ],
    });
    const thread = parseGmailResultText(textOf(replies.get(2)));
    expect(thread).toMatchObject({ kind: 'thread', threadId: 't1', subject: 'Design review', total: 1 });
    expect(thread?.kind === 'thread' && thread.messages[0]!.text).toBe(
      'Does Thursday work?\n\n[earlier quoted text trimmed]',
    );
    expect(textOf(replies.get(3))).toBe(formatDraftText());
    expect(parseGmailResultText(textOf(replies.get(4)))).toMatchObject({ kind: 'error', code: 'bad-request' });
    const listCall = hits.find((h) => h.path.startsWith('/gmail/v1/users/me/messages?'));
    expect(listCall?.path).toContain('maxResults=25');
    expect(hits.every((h) => h.auth === `Bearer ${TOKEN}`)).toBe(true);
    expect(hits.some((h) => h.path.includes('send') || h.path.includes('draft'))).toBe(false);
    expect(hits.filter((h) => h.path.includes('/threads/'))).toHaveLength(1);
  });

  it('says the token needs renewing on 401 and with no token file, and retries a 429 once', async () => {
    const stale = join(DIR, 'stale-token');
    await writeTokenFile(stale, 'ya29.expired-token');
    const good = join(DIR, 'good-token');
    await writeTokenFile(good, TOKEN);
    throttleOnce = true;
    const [expired, missing, throttled] = await Promise.all([
      run([callTool(1, 'gmail_search', { query: 'x' })], { MLX_GMAIL_TOKEN_FILE: stale, MLX_GMAIL_API_BASE: base }),
      run([callTool(1, 'gmail_read', { threadId: 't1' })], {
        MLX_GMAIL_TOKEN_FILE: join(DIR, 'none'),
        MLX_GMAIL_API_BASE: base,
      }),
      run([callTool(1, 'gmail_search', { query: 'x' })], { MLX_GMAIL_TOKEN_FILE: good, MLX_GMAIL_API_BASE: base }),
    ]);
    for (const out of [expired, missing]) {
      expect(parseGmailResultText(textOf(out.replies[0]))).toMatchObject({ kind: 'error', code: 'needs-token' });
      expect(out.stderr).toBe('');
    }
    expect(textOf(expired.replies[0])).toContain('Gmail access needs a new token');
    expect(parseGmailResultText(textOf(throttled.replies[0]))).toMatchObject({ kind: 'search' });
  });

  it('takes an API base only when it is a loopback test origin', () => {
    expect(readGmailConfig({ MLX_GMAIL_API_BASE: 'http://evil.example.com' }).apiBase).toBe(GMAIL_ORIGIN);
    expect(readGmailConfig({ MLX_GMAIL_API_BASE: 'https://gmail.googleapis.com.evil.io' }).apiBase).toBe(GMAIL_ORIGIN);
    expect(readGmailConfig({ MLX_GMAIL_API_BASE: base }).apiBase).toBe(base);
    expect(readGmailConfig({}).tokenFile).toBe('');
  });
});

describe('the token file', () => {
  it('is written 0600 in a 0700 folder by rename, read back, replaced and removed', async () => {
    const path = join(DIR, 'nested', 'access-token');
    await writeTokenFile(path, 'tok-1');
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(statSync(join(DIR, 'nested')).mode & 0o777).toBe(0o700);
    expect(readTokenFile(path)).toBe('tok-1');
    await writeTokenFile(path, 'tok-2');
    expect(readTokenFile(path)).toBe('tok-2');
    expect(readdirSync(join(DIR, 'nested'))).toEqual(['access-token']);
    await expect(writeTokenFile(path, 'has space')).rejects.toThrow();
    expect(readTokenFile(path)).toBe('tok-2');
    writeFileSync(path, 'two words');
    expect(readTokenFile(path)).toBeNull();
    await removeTokenFile(path);
    await removeTokenFile(path);
    expect(readTokenFile(path)).toBeNull();
  });
});

describe('mlx_gmail source', () => {
  const files = readdirSync(GMAIL_DIR, { recursive: true })
    .map(String)
    .filter((f) => f.endsWith('.ts'));

  it('scrubs its secrets from the env', () => {
    const env: NodeJS.ProcessEnv = {
      MLX_GMAIL_TOKEN_FILE: 'x',
      PORTATO_GOOGLE_CLIENT_SECRET: 's',
      XAI_API_KEY: 'k',
      GITHUB_TOKEN: 't',
      PATH: '/bin',
    };
    scrubEnv(env);
    expect(env).toEqual({ PATH: '/bin' });
  });

  it('never names console and has no send tool', () => {
    for (const file of files) {
      const text = readFileSync(join(GMAIL_DIR, file), 'utf8');
      expect([file, text.includes('console')]).toEqual([file, false]);
      expect([file, text.includes('messages/send')]).toEqual([file, false]);
    }
  });

  it('imports only node: built-ins and its own folder', () => {
    for (const file of files) {
      const text = readFileSync(join(GMAIL_DIR, file), 'utf8');
      for (const line of text.split('\n')) {
        const at = line.indexOf(" from '");
        if (!line.startsWith('import ') && !(line.startsWith('} from ') || at !== -1)) continue;
        if (at === -1 && !line.startsWith('} from ')) continue;
        const start = line.indexOf("'") + 1;
        const spec = line.slice(start, line.indexOf("'", start));
        const own = spec.startsWith('./');
        expect([file, spec, spec.startsWith('node:') || own]).toEqual([file, spec, true]);
      }
    }
  });
});
