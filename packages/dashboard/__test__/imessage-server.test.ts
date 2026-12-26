/**
 * Unit and stdio integration tests for the `mlx_imessage` MCP server: JSON-RPC methods (`initialize`, `ping`,
 * `tools/list`, `tools/call`), lenient argument parsing (snake_case + camelCase aliases, `date_range`, over-limit
 * clamping, invalid/over-cap rejection), missing config and concurrency caps, `scrubEnv`, `FrameReader` fragmentation
 * and over-cap drop, `askBroker` error handling, spawning `server-ts-bootstrap.ts` over real stdio against a fake
 * local socket, and module isolation checks.
 */

import { spawn } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { createServer, type Server, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test';

import { askBroker } from '../src/chat/imessage/broker-client.js';
import {
  REPLY_MAX_BYTES,
  replyLine,
  type IMessageBrokerAsk,
  type IMessageBrokerRequest,
} from '../src/chat/imessage/broker-wire.js';
import { STDERR_LINES } from '../src/chat/imessage/errors.js';
import {
  answerFrame,
  DEFAULT_PROTOCOL_VERSION,
  FrameReader,
  MAX_FRAME_BYTES,
  SERVER_NAME,
} from '../src/chat/imessage/mcp.js';
import {
  formatChatsText,
  formatDraftText,
  formatErrorText,
  formatHistoryHead,
  formatHistoryMessage,
  formatSearchHitsText,
  parseIMessageResultText,
} from '../src/chat/imessage/result-text.js';
import {
  DEFAULT_CHATS_LIMIT,
  DEFAULT_MESSAGES_LIMIT,
  DEFAULT_SEARCH_LIMIT,
  getMessagesArgs,
  IMessageTools,
  listChatsArgs,
  MAX_CALLS_IN_FLIGHT,
  MAX_CHATS_LIMIT,
  MAX_MESSAGES_LIMIT,
  MAX_QUERY_CHARS,
  MAX_SEARCH_LIMIT,
  MAX_TEXT_CHARS,
  readIMessageConfig,
  scrubEnv,
  searchMessagesArgs,
  sendMessageArgs,
  TOOL_DEFINITIONS,
} from '../src/chat/imessage/tools.js';

const IMESSAGE_DIR = fileURLToPath(new URL('../src/chat/imessage/', import.meta.url));
const BOOTSTRAP = join(IMESSAGE_DIR, 'server-ts-bootstrap.ts');
const TEST_KEY = 'a'.repeat(64);
const WRONG_KEY = 'f'.repeat(64);

interface RunResult {
  replies: Array<Record<string, unknown>>;
  stderr: string;
  code: number | null;
}

function runServer(chunks: string[], env: Record<string, string>): Promise<RunResult> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [BOOTSTRAP], {
      env: { PATH: process.env.PATH ?? '/usr/bin:/bin', NODE_NO_WARNINGS: '1', ...env },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8').on('data', (d: string) => {
      stdout += d;
    });
    child.stderr.setEncoding('utf8').on('data', (d: string) => {
      stderr += d;
    });
    child.on('error', reject);
    child.on('close', (code) => {
      const replies = stdout
        .split('\n')
        .filter((line) => line !== '')
        .map((line) => JSON.parse(line) as Record<string, unknown>);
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

function byId(out: RunResult): Map<unknown, Record<string, unknown>> {
  return new Map(out.replies.map((r) => [r.id, r]));
}

describe('mlx_imessage MCP protocol and FrameReader', () => {
  const tools = new IMessageTools(
    { endpoint: '/fake.sock', key: TEST_KEY },
    {
      ask: async (_target, req) => `ok:${req.tool}`,
    },
  );

  it('handles initialize, ping, notifications, tools/list, unknown methods and invalid frames', async () => {
    const initDefault = await answerFrame({ jsonrpc: '2.0', id: 1, method: 'initialize' }, tools);
    expect(initDefault).toEqual({
      jsonrpc: '2.0',
      id: 1,
      result: {
        protocolVersion: DEFAULT_PROTOCOL_VERSION,
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: SERVER_NAME, version: '1' },
      },
    });

    const initCustom = await answerFrame(
      { jsonrpc: '2.0', id: 'init-2', method: 'initialize', params: { protocolVersion: '2025-03-26' } },
      tools,
    );
    expect(initCustom?.result).toMatchObject({ protocolVersion: '2025-03-26', serverInfo: { name: 'mlx_imessage' } });

    expect(await answerFrame({ jsonrpc: '2.0', id: 2, method: 'ping' }, tools)).toEqual({
      jsonrpc: '2.0',
      id: 2,
      result: {},
    });

    expect(await answerFrame({ jsonrpc: '2.0', method: 'notifications/initialized' }, tools)).toBeNull();
    expect(await answerFrame({ jsonrpc: '2.0', id: 3, result: {} }, tools)).toBeNull();

    const list = await answerFrame({ jsonrpc: '2.0', id: 4, method: 'tools/list' }, tools);
    expect(list).toEqual({ jsonrpc: '2.0', id: 4, result: { tools: TOOL_DEFINITIONS } });

    const listed = (list!.result as { tools: Array<{ name: string; inputSchema: Record<string, unknown> }> }).tools;
    expect(listed.map((t) => t.name)).toEqual(['list_chats', 'get_messages', 'search_messages', 'send_message']);
    for (const def of listed) {
      expect(def.inputSchema.type).toBe('object');
      expect(def.inputSchema.additionalProperties).toBe(false);
    }

    const searchSchema = listed[2]!.inputSchema as {
      required: string[];
      properties: { date_range: { additionalProperties: boolean; properties: Record<string, unknown> } };
    };
    expect(searchSchema.required).toEqual(['query']);
    expect(searchSchema.properties.date_range.additionalProperties).toBe(false);
    expect(Object.keys(searchSchema.properties.date_range.properties).sort()).toEqual(['since', 'until']);

    expect(await answerFrame({ jsonrpc: '2.0', id: 5, method: 'resources/list' }, tools)).toEqual({
      jsonrpc: '2.0',
      id: 5,
      error: { code: -32601, message: 'Method not found' },
    });

    for (const bad of [
      null,
      'hello',
      [1, 2],
      { jsonrpc: '2.0', id: null, method: 'ping' },
      { id: {}, method: 'ping' },
    ]) {
      expect(await answerFrame(bad, tools)).toEqual({
        jsonrpc: '2.0',
        id: null,
        error: { code: -32600, message: 'Invalid request' },
      });
    }
  });

  it('reassembles fragmented chunks and drops over-cap frames cleanly', () => {
    const frames: string[] = [];
    let tooLargeCount = 0;
    const reader = new FrameReader(
      {
        frame: (text) => frames.push(text),
        tooLarge: () => {
          tooLargeCount += 1;
        },
      },
      32,
    );

    // Split a multi-byte UTF-8 JSON line across 1-byte chunks, plus a blank line.
    const raw = Buffer.from('{"a":"héllo"}\n   \n{"b":2}\n', 'utf8');
    for (let i = 0; i < raw.length; i += 2) {
      reader.push(raw.subarray(i, i + 2));
    }
    expect(frames).toEqual(['{"a":"héllo"}', '{"b":2}']);
    expect(tooLargeCount).toBe(0);

    // Push an oversized frame split over 3 chunks, followed by a normal frame in the last chunk.
    reader.push(Buffer.from('x'.repeat(20), 'utf8'));
    reader.push(Buffer.from('y'.repeat(20), 'utf8'));
    reader.push(Buffer.from('z'.repeat(20) + '\n{"after":true}\n', 'utf8'));

    expect(tooLargeCount).toBe(1);
    expect(frames).toEqual(['{"a":"héllo"}', '{"b":2}', '{"after":true}']);
  });
});

describe('mlx_imessage argument parsers and IMessageTools', () => {
  it('parses list_chats leniently with over-limit clamping and rejects invalid inputs', () => {
    expect(listChatsArgs(undefined)).toEqual({ limit: DEFAULT_CHATS_LIMIT, query: null });
    expect(listChatsArgs(null)).toEqual({ limit: DEFAULT_CHATS_LIMIT, query: null });
    expect(listChatsArgs({})).toEqual({ limit: DEFAULT_CHATS_LIMIT, query: null });
    expect(listChatsArgs({ limit: 999, query: '  Sam  ' })).toEqual({ limit: MAX_CHATS_LIMIT, query: 'Sam' });
    expect(listChatsArgs({ limit: 0 })).toEqual({ limit: 1, query: null });
    expect(listChatsArgs({ limit: -12 })).toEqual({ limit: 1, query: null });
    expect(listChatsArgs({ limit: '35', query: '   ' })).toEqual({ limit: 35, query: null });
    expect(listChatsArgs({ limit: '500' })).toEqual({ limit: MAX_CHATS_LIMIT, query: null });
    expect(listChatsArgs({ limit: 'abc' })).toEqual({ limit: DEFAULT_CHATS_LIMIT, query: null });
    expect(listChatsArgs({ query: 'a'.repeat(MAX_QUERY_CHARS) })).toEqual({
      limit: DEFAULT_CHATS_LIMIT,
      query: 'a'.repeat(MAX_QUERY_CHARS),
    });

    expect(listChatsArgs('bad')).toBeNull();
    expect(listChatsArgs([])).toBeNull();
    expect(listChatsArgs({ query: 123 })).toBeNull();
    expect(listChatsArgs({ query: 'a'.repeat(MAX_QUERY_CHARS + 1) })).toBeNull();
  });

  it('parses get_messages with snake_case and camelCase aliases', () => {
    expect(getMessagesArgs({ chat_id: ' any;-;+15551234567 ', since: '2026-01-01', limit: 25 })).toEqual({
      chatId: 'any;-;+15551234567',
      since: '2026-01-01',
      limit: 25,
    });
    expect(getMessagesArgs({ chatId: 'iMessage;+;chat42', limit: 500 })).toEqual({
      chatId: 'iMessage;+;chat42',
      since: null,
      limit: MAX_MESSAGES_LIMIT,
    });
    expect(getMessagesArgs({ chatGuid: 'any;-;sam@example.com' })).toEqual({
      chatId: 'any;-;sam@example.com',
      since: null,
      limit: DEFAULT_MESSAGES_LIMIT,
    });

    expect(getMessagesArgs(undefined)).toBeNull();
    expect(getMessagesArgs({})).toBeNull();
    expect(getMessagesArgs({ chat_id: '   ' })).toBeNull();
    expect(getMessagesArgs({ chat_id: 42 })).toBeNull();
    expect(getMessagesArgs({ chat_id: 'any;-;+1', since: 123 })).toBeNull();
    expect(getMessagesArgs({ chat_id: 'line1\nline2' })).toBeNull();
  });

  it('parses search_messages with date_range, dateRange, flat dates and clamping', () => {
    expect(
      searchMessagesArgs({
        query: 'dinner',
        contact: 'Sam',
        date_range: { since: '2026-01-01', until: '2026-01-31' },
        limit: 999,
      }),
    ).toEqual({
      query: 'dinner',
      contact: 'Sam',
      since: '2026-01-01',
      until: '2026-01-31',
      limit: MAX_SEARCH_LIMIT,
    });

    expect(
      searchMessagesArgs({
        query: '  flight  ',
        dateRange: { since: '2026-02-01' },
        until: '2026-02-15',
      }),
    ).toEqual({
      query: 'flight',
      contact: null,
      since: '2026-02-01',
      until: '2026-02-15',
      limit: DEFAULT_SEARCH_LIMIT,
    });

    expect(searchMessagesArgs({ query: 'hi', since: '2026-03-01', limit: 0 })).toEqual({
      query: 'hi',
      contact: null,
      since: '2026-03-01',
      until: null,
      limit: 1,
    });

    expect(searchMessagesArgs({})).toBeNull();
    expect(searchMessagesArgs({ query: '   ' })).toBeNull();
    expect(searchMessagesArgs({ query: 'x'.repeat(MAX_QUERY_CHARS + 1) })).toBeNull();
    expect(searchMessagesArgs({ query: 'hi', date_range: 'last-week' })).toBeNull();
    expect(searchMessagesArgs({ query: 'hi', date_range: [] })).toBeNull();
    expect(searchMessagesArgs({ query: 'hi', date_range: { since: 1234 } })).toBeNull();
    expect(searchMessagesArgs({ query: 'hi', contact: 999 })).toBeNull();
  });

  it('parses send_message with snake_case, camelCase and to aliases, and rejects empty or over-cap inputs', () => {
    expect(
      sendMessageArgs({
        chat_id_or_handle: 'any;-;+15551234567',
        text: 'See you at 7!\nBring jackets.',
        attachment_path: '/Users/me/map.png',
      }),
    ).toEqual({
      target: 'any;-;+15551234567',
      text: 'See you at 7!\nBring jackets.',
      attachmentPath: '/Users/me/map.png',
    });

    expect(
      sendMessageArgs({
        chatIdOrHandle: 'iMessage;+;chat9',
        text: 'On my way',
        attachmentPath: '/Users/me/photo.jpg',
      }),
    ).toEqual({
      target: 'iMessage;+;chat9',
      text: 'On my way',
      attachmentPath: '/Users/me/photo.jpg',
    });

    expect(sendMessageArgs({ to: '+15550001111', text: 'Hi' })).toEqual({
      target: '+15550001111',
      text: 'Hi',
      attachmentPath: null,
    });

    expect(sendMessageArgs({ chatId: 'any;-;sam@example.com', text: '', attachment_path: '/tmp/a.png' })).toEqual({
      target: 'any;-;sam@example.com',
      text: '',
      attachmentPath: '/tmp/a.png',
    });

    expect(sendMessageArgs({ to: '+1555', text: 'a'.repeat(MAX_TEXT_CHARS) })).toEqual({
      target: '+1555',
      text: 'a'.repeat(MAX_TEXT_CHARS),
      attachmentPath: null,
    });

    expect(sendMessageArgs({ chat_id_or_handle: '+1555', text: '' })).toBeNull();
    expect(sendMessageArgs({ chat_id_or_handle: '+1555', text: '   ' })).toBeNull();
    expect(sendMessageArgs({ chat_id_or_handle: '+1555', text: 'a'.repeat(MAX_TEXT_CHARS + 1) })).toBeNull();
    expect(sendMessageArgs({ chat_id_or_handle: '', text: 'hi' })).toBeNull();
    expect(sendMessageArgs({ text: 'hi' })).toBeNull();
    expect(sendMessageArgs({ chat_id_or_handle: '+1555', text: 'hi', attachment_path: 42 })).toBeNull();
    expect(sendMessageArgs({ chat_id_or_handle: '+1555', text: 'hi', attachment_path: '/tmp/a\0b.png' })).toBeNull();
    expect(sendMessageArgs({ chat_id_or_handle: '+1555', text: 'hi\0there' })).toBeNull();

    // Conflicting attachment aliases are rejected or normalized consistently (never authorizing an unpreviewed path).
    expect(
      sendMessageArgs({
        chat_id_or_handle: '+15551234567',
        text: 'hi',
        attachment_path: '/tmp/a.png',
        attachmentPath: '/etc/passwd',
      }),
    ).toBeNull();
    expect(
      sendMessageArgs({
        chat_id_or_handle: '+15551234567',
        text: 'hi',
        attachment_path: '',
        attachmentPath: '/etc/passwd',
      }),
    ).toEqual({
      target: '+15551234567',
      text: 'hi',
      attachmentPath: null,
    });
    expect(
      sendMessageArgs({
        chat_id_or_handle: '+15551234567',
        text: 'hi',
        attachment_path: '/tmp/a.png',
        attachmentPath: '/tmp/a.png',
      }),
    ).toEqual({
      target: '+15551234567',
      text: 'hi',
      attachmentPath: '/tmp/a.png',
    });
    expect(
      sendMessageArgs({
        chat_id_or_handle: '+15551234567',
        text: 'hi',
        attachment_path: '/tmp/a.png',
        attachmentPath: '',
      }),
    ).toEqual({
      target: '+15551234567',
      text: 'hi',
      attachmentPath: '/tmp/a.png',
    });
  });

  it('enforces config presence, concurrency limit and error safety in IMessageTools', async () => {
    const called: IMessageBrokerRequest[] = [];
    const missing = new IMessageTools(
      { endpoint: '', key: TEST_KEY },
      {
        ask: async (_target, req) => {
          called.push(req);
          return 'never';
        },
      },
    );
    expect(parseIMessageResultText(await missing.call('list_chats', {}))).toMatchObject({
      kind: 'error',
      code: 'unavailable',
    });
    expect(called).toHaveLength(0);

    const badKey = new IMessageTools(
      { endpoint: '/tmp/s', key: '' },
      {
        ask: async () => 'never',
      },
    );
    expect(parseIMessageResultText(await badKey.call('list_chats', {}))).toMatchObject({
      kind: 'error',
      code: 'unavailable',
    });

    // Concurrency cap: MAX_CALLS_IN_FLIGHT = 4 allowed, 5th rejected with rate-limited.
    const releases: Array<() => void> = [];
    const limited = new IMessageTools(
      { endpoint: '/tmp/s', key: TEST_KEY },
      {
        ask: () =>
          new Promise<string>((resolve) => {
            releases.push(() => resolve(formatChatsText([])));
          }),
      },
    );
    const inFlight = Array.from({ length: MAX_CALLS_IN_FLIGHT }, () => limited.call('list_chats', {}));
    const fifth = await limited.call('list_chats', {});
    expect(parseIMessageResultText(fifth)).toMatchObject({ kind: 'error', code: 'rate-limited' });
    expect(releases).toHaveLength(MAX_CALLS_IN_FLIGHT);

    // Release one slot; another call can proceed.
    releases[0]!();
    expect(parseIMessageResultText(await inFlight[0]!)).toMatchObject({ kind: 'chats', chats: [] });
    const sixth = limited.call('list_chats', {});
    expect(releases).toHaveLength(MAX_CALLS_IN_FLIGHT + 1);
    for (let i = 1; i < releases.length; i++) releases[i]!();
    await Promise.all([...inFlight.slice(1), sixth]);

    // Throwing ask dependency is caught and turned into imessage-error.
    const crashing = new IMessageTools(
      { endpoint: '/tmp/s', key: TEST_KEY },
      {
        ask: async () => {
          throw new Error('boom');
        },
      },
    );
    expect(parseIMessageResultText(await crashing.call('list_chats', {}))).toMatchObject({
      kind: 'error',
      code: 'imessage-error',
    });

    // Unknown tool returns bad-request without hitting ask.
    expect(parseIMessageResultText(await crashing.call('delete_chat', {}))).toMatchObject({
      kind: 'error',
      code: 'bad-request',
    });
  });

  it('validates config keys and scrubs secrets from env', () => {
    expect(readIMessageConfig({ MLX_IMESSAGE_ENDPOINT: '/s', MLX_IMESSAGE_KEY: 'short' })).toEqual({
      endpoint: '/s',
      key: '',
    });
    expect(readIMessageConfig({ MLX_IMESSAGE_ENDPOINT: '/s', MLX_IMESSAGE_KEY: 'A'.repeat(64) })).toEqual({
      endpoint: '/s',
      key: '',
    });
    expect(readIMessageConfig({ MLX_IMESSAGE_ENDPOINT: '/s', MLX_IMESSAGE_KEY: TEST_KEY })).toEqual({
      endpoint: '/s',
      key: TEST_KEY,
    });
    expect(readIMessageConfig({})).toEqual({ endpoint: '', key: '' });

    const env: NodeJS.ProcessEnv = {
      MLX_IMESSAGE_ENDPOINT: '/tmp/im.sock',
      MLX_IMESSAGE_KEY: TEST_KEY,
      MLX_IMESSAGE_EXTRA: '1',
      PORTATO_GOOGLE_CLIENT_SECRET: 's',
      XAI_API_KEY: 'x',
      OPENAI_API_KEY: 'o',
      GITHUB_TOKEN: 't',
      APP_CLIENT_SECRET: 'sec',
      PATH: '/usr/bin:/bin',
      HOME: '/Users/tester',
    };
    scrubEnv(env);
    expect(env).toEqual({ PATH: '/usr/bin:/bin', HOME: '/Users/tester' });
  });
});

describe('mlx_imessage over real stdio and local socket', () => {
  const dir = mkdtempSync(join(tmpdir(), 'mlxim-'));
  const socketPath = join(dir, 'broker.sock');
  const received: IMessageBrokerRequest[] = [];
  let mode: 'normal' | 'close-immediately' | 'hang' | 'oversized-reply' = 'normal';
  const activeSockets = new Set<Socket>();
  let server: Server;

  beforeAll(async () => {
    server = createServer((socket) => {
      activeSockets.add(socket);
      socket.on('close', () => activeSockets.delete(socket));
      socket.on('error', () => {});
      if (mode === 'close-immediately') {
        socket.destroy();
        return;
      }
      if (mode === 'hang') {
        socket.resume();
        return;
      }
      let buf = '';
      socket.setEncoding('utf8').on('data', (chunk: string) => {
        buf += chunk;
        const nl = buf.indexOf('\n');
        if (nl === -1) return;
        const line = buf.slice(0, nl);
        if (mode === 'oversized-reply') {
          socket.end(`${replyLine('z'.repeat(REPLY_MAX_BYTES + 100))}`);
          return;
        }
        const ask = JSON.parse(line) as IMessageBrokerAsk;
        if (ask.v !== 1 || ask.key !== TEST_KEY) {
          socket.end(replyLine(formatErrorText('unavailable')));
          return;
        }
        received.push(ask.request);
        switch (ask.request.tool) {
          case 'list_chats':
            socket.end(
              replyLine(
                formatChatsText(
                  [
                    {
                      guid: 'any;-;+15551234567',
                      name: 'Sam Ortiz',
                      handle: '+15551234567',
                      service: 'iMessage',
                      isGroup: false,
                      date: '2026-12-25T14:00:00Z',
                      messages: 12,
                      preview: 'See you tonight!',
                    },
                  ],
                  ask.request.query,
                ),
              ),
            );
            break;
          case 'get_messages': {
            const head = formatHistoryHead(ask.request.chatId, 'Sam Ortiz', 1, 1, false);
            const msg = formatHistoryMessage(
              {
                id: 'msg-1',
                from: 'Sam Ortiz',
                me: false,
                date: '2026-12-25T14:00:00Z',
                edited: false,
                retracted: false,
                attachments: [],
                text: 'See you tonight!',
              },
              1,
              1,
            );
            socket.end(replyLine(`${head}\n\n${msg}`));
            break;
          }
          case 'search_messages':
            socket.end(
              replyLine(
                formatSearchHitsText(ask.request.query, [
                  {
                    id: 'msg-1',
                    chatGuid: 'any;-;+15551234567',
                    chatName: 'Sam Ortiz',
                    from: 'Sam Ortiz',
                    me: false,
                    date: '2026-12-25T14:00:00Z',
                    snippet: 'See you tonight!',
                  },
                ]),
              ),
            );
            break;
          case 'send_message':
            socket.end(
              replyLine(
                formatDraftText({
                  target: ask.request.target,
                  chatGuid: 'any;-;+15551234567',
                  handle: '+15551234567',
                  recipient: 'Sam Ortiz',
                  attachment: ask.request.attachmentPath,
                }),
              ),
            );
            break;
        }
      });
    });
    await new Promise<void>((resolve) => server.listen(socketPath, resolve));
  });

  afterAll(async () => {
    for (const sock of activeSockets) sock.destroy();
    await new Promise<void>((resolve) => server.close(() => resolve()));
    rmSync(dir, { recursive: true, force: true });
  });

  it('answers initialize, ping, tools/list, and all 4 tools over real stdio', async () => {
    mode = 'normal';
    received.length = 0;

    const out = await runServer(
      [
        frame({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } }),
        frame({ jsonrpc: '2.0', method: 'notifications/initialized' }),
        frame({ jsonrpc: '2.0', id: 2, method: 'ping' }),
        frame({ jsonrpc: '2.0', id: 3, method: 'tools/list' }),
        frame({ jsonrpc: '2.0', id: 4, method: 'resources/list' }),
        callTool(5, 'list_chats', { limit: 100, query: 'Sam' }),
        callTool(6, 'get_messages', { chatId: 'any;-;+15551234567', since: '2026-12-01', limit: 250 }),
        callTool(7, 'search_messages', {
          query: 'tonight',
          contact: 'Sam',
          date_range: { since: '2026-12-01', until: '2026-12-31' },
          limit: 80,
        }),
        callTool(8, 'send_message', {
          chatIdOrHandle: 'any;-;+15551234567',
          text: 'On my way!',
          attachmentPath: '/Users/me/map.png',
        }),
        callTool(9, 'send_message', { to: '+15551234567', text: '' }),
      ],
      {
        MLX_IMESSAGE_ENDPOINT: socketPath,
        MLX_IMESSAGE_KEY: TEST_KEY,
        PORTATO_GOOGLE_CLIENT_SECRET: 'must-be-scrubbed',
        XAI_API_KEY: 'must-be-scrubbed',
      },
    );

    expect(out.code).toBe(0);
    expect(out.stderr).toBe('');
    const replies = byId(out);

    expect(replies.get(1)!.result).toMatchObject({ serverInfo: { name: 'mlx_imessage', version: '1' } });
    expect(replies.get(2)!.result).toEqual({});
    const listed = (replies.get(3)!.result as { tools: Array<{ name: string }> }).tools;
    expect(listed.map((t) => t.name)).toEqual(['list_chats', 'get_messages', 'search_messages', 'send_message']);
    expect(replies.get(4)!.error).toEqual({ code: -32601, message: 'Method not found' });

    expect(parseIMessageResultText(textOf(replies.get(5)))).toMatchObject({
      kind: 'chats',
      query: 'Sam',
      chats: [{ guid: 'any;-;+15551234567', name: 'Sam Ortiz' }],
    });
    expect(parseIMessageResultText(textOf(replies.get(6)))).toMatchObject({
      kind: 'messages',
      chatGuid: 'any;-;+15551234567',
      messages: [{ id: 'msg-1', text: 'See you tonight!' }],
    });
    expect(parseIMessageResultText(textOf(replies.get(7)))).toMatchObject({
      kind: 'search',
      query: 'tonight',
      hits: [{ id: 'msg-1', chatGuid: 'any;-;+15551234567' }],
    });
    expect(parseIMessageResultText(textOf(replies.get(8)))).toMatchObject({
      kind: 'draft',
      draft: { target: 'any;-;+15551234567', attachment: '/Users/me/map.png' },
    });
    expect(parseIMessageResultText(textOf(replies.get(9)))).toMatchObject({
      kind: 'error',
      code: 'bad-request',
    });

    expect(received).toEqual([
      { tool: 'list_chats', limit: MAX_CHATS_LIMIT, query: 'Sam' },
      { tool: 'get_messages', chatId: 'any;-;+15551234567', since: '2026-12-01', limit: MAX_MESSAGES_LIMIT },
      {
        tool: 'search_messages',
        query: 'tonight',
        contact: 'Sam',
        since: '2026-12-01',
        until: '2026-12-31',
        limit: MAX_SEARCH_LIMIT,
      },
      {
        tool: 'send_message',
        target: 'any;-;+15551234567',
        text: 'On my way!',
        attachmentPath: '/Users/me/map.png',
      },
    ]);
  });

  it('reports only fixed stderr lines on bad or oversized frames and keeps serving', async () => {
    mode = 'normal';
    const oversized = `${'a'.repeat(MAX_FRAME_BYTES + 16)}\n`;
    const out = await runServer(['not json at all\n', oversized, frame({ jsonrpc: '2.0', id: 1, method: 'ping' })], {});
    expect(out.code).toBe(0);
    expect(out.stderr).toBe(`${STDERR_LINES.badFrame}${STDERR_LINES.frameTooLarge}`);
    expect(out.replies).toEqual([{ jsonrpc: '2.0', id: 1, result: {} }]);
  });

  it('returns unavailable for missing config or wrong session key with empty stderr', async () => {
    mode = 'normal';
    const [missing, wrongKey] = await Promise.all([
      runServer([callTool(1, 'list_chats', {})], {}),
      runServer([callTool(1, 'list_chats', {})], { MLX_IMESSAGE_ENDPOINT: socketPath, MLX_IMESSAGE_KEY: WRONG_KEY }),
    ]);
    for (const out of [missing, wrongKey]) {
      expect(out.code).toBe(0);
      expect(out.stderr).toBe('');
      expect(parseIMessageResultText(textOf(out.replies[0]))).toMatchObject({
        kind: 'error',
        code: 'unavailable',
      });
    }
  });

  it('returns imessage-error from askBroker on connection refusal, premature close, timeout and oversized reply', async () => {
    const req: IMessageBrokerRequest = { tool: 'list_chats', limit: 10, query: null };

    const refused = await askBroker({ endpoint: join(dir, 'missing.sock'), key: TEST_KEY }, req);
    expect(parseIMessageResultText(refused)).toMatchObject({ kind: 'error', code: 'imessage-error' });

    mode = 'close-immediately';
    const closed = await askBroker({ endpoint: socketPath, key: TEST_KEY }, req);
    expect(parseIMessageResultText(closed)).toMatchObject({ kind: 'error', code: 'imessage-error' });

    mode = 'hang';
    const timedOut = await askBroker({ endpoint: socketPath, key: TEST_KEY }, req, 50);
    expect(parseIMessageResultText(timedOut)).toMatchObject({ kind: 'error', code: 'imessage-error' });

    mode = 'oversized-reply';
    const tooBig = await askBroker({ endpoint: socketPath, key: TEST_KEY }, req);
    expect(parseIMessageResultText(tooBig)).toMatchObject({ kind: 'error', code: 'imessage-error' });

    mode = 'normal';
  });
});

describe('mlx_imessage source isolation', () => {
  const files = readdirSync(IMESSAGE_DIR, { recursive: true })
    .map(String)
    .filter((f) => f.endsWith('.ts'));

  it('imports only node: built-ins and its own folder with .js specifiers', () => {
    for (const file of files) {
      const text = readFileSync(join(IMESSAGE_DIR, file), 'utf8');
      for (const line of text.split('\n')) {
        const at = line.indexOf(" from '");
        if (at === -1) continue;
        const start = at + " from '".length;
        const end = line.indexOf("'", start);
        if (end === -1) continue;
        const spec = line.slice(start, end);
        const valid = spec.startsWith('node:') || (spec.startsWith('./') && spec.endsWith('.js'));
        expect([file, spec, valid]).toEqual([file, spec, true]);
      }
    }
  });

  it('never uses console, osascript, sqlite or @mlx-node/core and loads only the 7 server modules', () => {
    const loaded = new Set<string>();
    const visit = (file: string): void => {
      if (loaded.has(file)) return;
      loaded.add(file);
      const text = readFileSync(join(IMESSAGE_DIR, file), 'utf8');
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
      'errors.ts',
      'mcp.ts',
      'result-text.ts',
      'server.ts',
      'tools.ts',
    ]);

    for (const file of files) {
      const text = readFileSync(join(IMESSAGE_DIR, file), 'utf8');
      const lower = text.toLowerCase();
      expect([file, lower.includes('console')]).toEqual([file, false]);
      expect([file, lower.includes('osascript')]).toEqual([file, false]);
      expect([file, lower.includes('sqlite')]).toEqual([file, false]);
      expect([file, lower.includes('@mlx-node/')]).toEqual([file, false]);
    }
  });
});
