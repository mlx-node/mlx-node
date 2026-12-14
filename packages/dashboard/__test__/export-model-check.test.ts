/**
 * Export for debug's model check: the redacted text it reads, the request it sends (no tools, one answer, the app's
 * token), the parts it cuts, and that a cut, malformed or failed answer is an error and never "nothing found".
 */

import { createServer, type IncomingMessage, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { createMessage, type MessageAnswer } from '../src/chat/agent/select-model.js';
import { checkText, type Snapshot } from '../src/export/export.js';
import { FindingTable } from '../src/export/findings.js';
import { CHECK_PARTS_MAX, ModelChecks, partChars, type CheckEngine } from '../src/export/model-check.js';
import type { ExportCheckState } from '../src/export/types.js';

const KEY = 'sk-test-LEAKCANARY-0123456789abcdef';
const SESSION = '01b30000-0000-7000-8000-000000000001';
const SNAP = '00000000-0000-4000-8000-000000000001';
const ENGINE: CheckEngine = {
  url: 'http://127.0.0.1:1',
  token: 'inference-token',
  resident: ['qwen3.5-4b', 'qwen3.5-27b'],
  windows: new Map([
    ['qwen3.5-4b', 8_192],
    ['qwen3.5-27b', 262_144],
  ]),
};

function snapshot(transcript: string): Snapshot {
  return {
    id: SNAP,
    sessionId: SESSION,
    takenAt: 0,
    files: [
      {
        path: 'conversation/transcript.md',
        groups: ['conversation'],
        format: 'text',
        raw: transcript,
        label: 'Transcript',
        messages: false,
      },
      {
        path: 'agent/system_prompt.txt',
        groups: ['agent'],
        format: 'text',
        raw: 'not read by the check',
        label: 'x',
        messages: false,
      },
    ],
    subagents: 0,
    host: {
      needles: [KEY],
      keysComplete: true,
      names: { home: '/Users/bob', user: 'bob', host: 'Bobs-Mac.local' },
      setup: {
        portato: '0',
        platform: 'darwin',
        release: '',
        arch: 'arm64',
        chip: null,
        memoryBytes: null,
        agent: null,
        models: [],
      },
      engine: null,
    },
    table: new FindingTable(),
    personal: null,
    knownIds: new Set(),
    model: 'qwen3.5-27b',
    omissions: [],
    perfSummary: null,
  };
}

interface Sent {
  payload: Record<string, unknown>;
  signal: AbortSignal;
}

function checks(
  answer: (sent: Sent, n: number) => Promise<MessageAnswer> | MessageAnswer,
  text = '## Message 1\n\nhello',
  engine: CheckEngine | null = ENGINE,
  total = text.length,
): { checks: ModelChecks; sent: Sent[] } {
  const sent: Sent[] = [];
  const service = new ModelChecks({
    engine: async () => engine,
    text: async () => ({ text, total, model: 'qwen3.5-27b' }),
    send: async (_target, payload, options) => {
      const one = { payload: JSON.parse(payload) as Record<string, unknown>, signal: options.signal };
      sent.push(one);
      return answer(one, sent.length - 1);
    },
  });
  return { checks: service, sent };
}

async function settle(service: ModelChecks, id: string): Promise<ExportCheckState> {
  for (let i = 0; i < 200; i++) {
    const state = service.get(SESSION, id)!;
    if (state.state !== 'running') return state;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error('check still running');
}

const END = (text: string): MessageAnswer => ({ text, stopReason: 'end_turn' });

describe('model check text', () => {
  it('reads the transcripts only, with keys, emails, the home and the user name already replaced', async () => {
    const { text, total } = await checkText(
      snapshot(`## Message 1\n\nkey ${KEY}, mail ann.lee@example.com, in /Users/bob/proj as bob\n`),
    );
    expect(total).toBe(text.length);
    expect(text).not.toContain('LEAKCANARY');
    expect(text).not.toContain('ann.lee@example.com');
    expect(text).not.toContain('/Users/bob');
    expect(text).toContain('[secret_1]');
    expect(text).toContain('[email_1]');
    expect(text).toContain('~/proj');
    expect(text).not.toContain('not read by the check');
  });
});

describe('model check coverage', () => {
  it('tells the length of all the transcripts past the 4 MiB cap', async () => {
    const { text, total } = await checkText(snapshot(`## Message 1\n\n${'plain words here\n'.repeat(400_000)}`));
    expect(text.length).toBe(4 * 1024 * 1024);
    expect(total).toBeGreaterThan(6_000_000);
  });

  it('says the share of all the transcripts, not of the capped text it was given', async () => {
    const { checks: service } = checks(() => END('- none'), 'hello there\n', ENGINE, 48);
    const started = await service.start(SESSION, SNAP);
    if (started === null || started === 'expired') throw new Error('not started');
    expect(await settle(service, started.check)).toMatchObject({ state: 'done', share: 0.25 });
  });
});

describe('model checks', () => {
  it("sends one plain answer request with no tools, on the session's model when it is loaded", async () => {
    const { checks: service, sent } = checks(() => END('- 1 | name | Ann Lee'));
    const started = await service.start(SESSION, SNAP);
    if (started === null || started === 'expired') throw new Error('not started');
    expect(await settle(service, started.check)).toEqual({
      state: 'done',
      model: 'qwen3.5-27b',
      rows: [{ message: 1, kind: 'name', text: 'Ann Lee' }],
      share: 1,
    });
    expect(sent).toHaveLength(1);
    const payload = sent[0]!.payload;
    expect(Object.keys(payload).sort()).toEqual(
      ['max_tokens', 'messages', 'model', 'stream', 'system', 'temperature', 'thinking'].sort(),
    );
    expect(payload).toMatchObject({ model: 'qwen3.5-27b', stream: false, thinking: { type: 'disabled' } });
    expect(JSON.stringify(payload.messages)).toContain('## Message 1');
  });

  it('takes another loaded model when the session model is not loaded, and none when nothing is loaded', async () => {
    const other = { ...ENGINE, resident: ['qwen3.5-4b'] };
    const { checks: service, sent } = checks(() => END('- none'), 'hi', other);
    const started = await service.start(SESSION, SNAP);
    if (started === null || started === 'expired') throw new Error('not started');
    expect(await settle(service, started.check)).toMatchObject({ state: 'done', model: 'qwen3.5-4b', rows: [] });
    expect(sent[0]!.payload.model).toBe('qwen3.5-4b');
    expect(await checks(() => END('- none'), 'hi', { ...ENGINE, resident: [] }).checks.start(SESSION, SNAP)).toBeNull();
    expect(await checks(() => END('- none'), 'hi', null).checks.start(SESSION, SNAP)).toBeNull();
  });

  it('cuts a long text in parts that fit the window, up to the cap, and says how much it read', async () => {
    const line = `${'word '.repeat(40)}\n`;
    const text = line.repeat(Math.ceil((partChars(8_192) * (CHECK_PARTS_MAX + 4)) / line.length));
    const small = { ...ENGINE, resident: ['qwen3.5-4b'] };
    const { checks: service, sent } = checks(
      (_s, n) => END(n === 1 ? '- 3 | codename | Falcon' : '- none'),
      text,
      small,
    );
    const started = await service.start(SESSION, SNAP);
    if (started === null || started === 'expired') throw new Error('not started');
    const state = await settle(service, started.check);
    expect(sent).toHaveLength(CHECK_PARTS_MAX);
    for (const one of sent) {
      const content = (one.payload.messages as Array<{ content: string }>)[0]!.content;
      expect(content.length).toBeLessThan(partChars(8_192) + 200);
    }
    expect(state.state).toBe('done');
    if (state.state !== 'done') return;
    expect(state.rows).toEqual([{ message: 3, kind: 'codename', text: 'Falcon' }]);
    expect(state.share).toBeGreaterThan(0.5);
    expect(state.share).toBeLessThan(1);
  });

  it('a cut, malformed or failed answer is an error, never "nothing found"', async () => {
    const answers: MessageAnswer[] = [
      { text: '- none', stopReason: 'max_tokens' },
      { text: '- 1 | name | Ann', stopReason: 'model_context_window_exceeded' },
      END('I could not find anything worth flagging.'),
      END(''),
      'socket',
      'busy',
      'auth',
      'failed',
      'timeout',
    ];
    for (const answer of answers) {
      const { checks: service } = checks(() => answer);
      const started = await service.start(SESSION, SNAP);
      if (started === null || started === 'expired') throw new Error('not started');
      const state = await settle(service, started.check);
      expect(state.state, JSON.stringify(answer)).toBe('failed');
    }
  });

  it('a later part that fails fails the whole check', async () => {
    const text = `${'x '.repeat(10)}\n`.repeat(Math.ceil((partChars(8_192) * 2) / 21));
    const small = { ...ENGINE, resident: ['qwen3.5-4b'] };
    const { checks: service } = checks((_s, n) => (n === 0 ? END('- 1 | name | Ann') : 'socket'), text, small);
    const started = await service.start(SESSION, SNAP);
    if (started === null || started === 'expired') throw new Error('not started');
    expect((await settle(service, started.check)).state).toBe('failed');
  });

  it('cancel aborts the request in flight and forgets the check; another session cannot see or stop it', async () => {
    const late: { release: () => void } = { release: () => {} };
    const { checks: service, sent } = checks(
      (one) =>
        new Promise<MessageAnswer>((resolve) => {
          late.release = () => resolve(END('- 1 | name | late'));
          one.signal.addEventListener('abort', () => resolve('aborted'));
        }),
    );
    const started = await service.start(SESSION, SNAP);
    if (started === null || started === 'expired') throw new Error('not started');
    await new Promise((resolve) => setTimeout(resolve, 5));
    expect(service.get('01b30000-0000-7000-8000-0000000000ff', started.check)).toBeNull();
    expect(service.cancel('01b30000-0000-7000-8000-0000000000ff', started.check)).toBe(false);
    expect(service.get(SESSION, started.check)).toMatchObject({ state: 'running' });
    expect(service.cancel(SESSION, started.check)).toBe(true);
    expect(sent[0]!.signal.aborted).toBe(true);
    late.release();
    expect(service.get(SESSION, started.check)).toBeNull();
  });

  it('an expired scan is said so', async () => {
    const service = new ModelChecks({
      engine: async () => ENGINE,
      text: async () => 'expired',
      send: async () => END('- none'),
    });
    expect(await service.start(SESSION, SNAP)).toBe('expired');
  });
});

describe('the message call', () => {
  let server: Server | null = null;
  afterEach(() => {
    server?.close();
    server = null;
  });

  async function engine(
    reply: (body: Record<string, unknown>, req: IncomingMessage) => { status: number; body: unknown },
  ): Promise<string> {
    server = createServer((req, res) => {
      let raw = '';
      req.on('data', (c: Buffer) => (raw += c.toString('utf8')));
      req.on('end', () => {
        const out = reply(JSON.parse(raw) as Record<string, unknown>, req);
        res.writeHead(out.status, { 'content-type': 'application/json' });
        res.end(JSON.stringify(out.body));
      });
    });
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', resolve));
    return `http://127.0.0.1:${(server!.address() as AddressInfo).port}`;
  }

  it('posts to /v1/messages with the token and reads the text and the stop reason', async () => {
    let seen: { path?: string; key?: string; tools?: boolean } = {};
    const url = await engine((body, req) => {
      seen = { path: req.url, key: req.headers['x-api-key'] as string, tools: 'tools' in body };
      return {
        status: 200,
        body: {
          content: [
            { type: 'thinking', thinking: 'x' },
            { type: 'text', text: '- none' },
          ],
          stop_reason: 'end_turn',
        },
      };
    });
    const answer = await createMessage({ url, token: 'tok-1' }, JSON.stringify({ model: 'm', messages: [] }), {
      maxMs: 5_000,
    });
    expect(answer).toEqual({ text: '- none', stopReason: 'end_turn' });
    expect(seen).toEqual({ path: '/v1/messages', key: 'tok-1', tools: false });
  });

  it('maps refusals and odd bodies to errors, and never reaches past loopback', async () => {
    for (const [status, body, want] of [
      [401, {}, 'auth'],
      [409, {}, 'busy'],
      [500, {}, 'failed'],
      [200, { content: 'x' }, 'failed'],
    ] as const) {
      const url = await engine(() => ({ status, body }));
      expect(await createMessage({ url, token: 't' }, '{}', { maxMs: 5_000 })).toBe(want);
      server?.close();
      server = null;
    }
    expect(await createMessage({ url: 'http://example.com', token: 't' }, '{}', { maxMs: 5_000 })).toBe('socket');
  });
});
