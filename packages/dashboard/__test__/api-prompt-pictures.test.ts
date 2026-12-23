/**
 * `GET /api/sessions/:id/prompt-pictures?keys=…`: the key parser, the host's answer (live keys from the Chat service,
 * the rest read on the worker in one call, in key order), and the route end to end on a real runtime over both agent
 * homes (Work and the Sessions tab read the user's home, Chat its own).
 */

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { SessionDetailResponse, SessionPromptPicturesResponse } from '../src/agent-sessions/types.js';
import { routeThreadFor } from '../src/api/dispatch.js';
import { failure, type ApiResponse } from '../src/api/errors.js';
import { answerPromptPictures, type LivePicture, parsePictureKeys } from '../src/api/handlers/sessions.js';
import { pictureKey } from '../src/chat/attachment-rule.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import { createRemoteScopedRuntime } from '../src/remote/scope.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import { type EventLine, userLine, writeSession } from './helpers/agent-session-files.js';
import { createTestClient, type TestClient } from './helpers/api-client.js';

const UUID = '5f2c9a10-3b4d-4e6f-8a7b-9c0d1e2f3a4b';
const LIVE = `live:${UUID}`;

describe('parsePictureKeys', () => {
  it('reads disk and live keys at the last dot, in order', () => {
    expect(parsePictureKeys(`p0.0,p12.3,${LIVE}.1`)).toEqual([
      { key: 'p0.0', block: 0, kind: 'disk', prompt: 0 },
      { key: 'p12.3', block: 3, kind: 'disk', prompt: 12 },
      { key: `${LIVE}.1`, block: 1, kind: 'live', ref: LIVE },
    ]);
  });

  // Mutation: accept any text after `live:` → a ref that is no UUID reaches the host's map.
  it.each([
    ['nothing', null],
    ['empty', ''],
    ['no dot', 'p3'],
    ['no block', 'p3.'],
    ['no ref', '.0'],
    ['another letter', 'q3.0'],
    ['a sign', 'p-1.0'],
    ['a block that is no number', 'p1.x'],
    ['a fraction', 'p1.0.5'],
    ['an empty key', 'p1.0,'],
    ['a live ref that is no UUID', 'live:xyz.0'],
    ['an upper-case UUID', `live:${UUID.toUpperCase()}.0`],
    ['a block past six digits', 'p1.1234567'],
  ])('refuses %s', (_what, text) => {
    expect(typeof parsePictureKeys(text)).toBe('string');
  });

  it('takes 8 keys, not 9', () => {
    const keys = (n: number) => Array.from({ length: n }, (_, i) => `p0.${i}`).join(',');
    expect(parsePictureKeys(keys(8))).toHaveLength(8);
    expect(parsePictureKeys(keys(9))).toBe('keys must name at most 8 pictures');
  });
});

describe('answerPromptPictures', () => {
  const ok = (body: SessionPromptPicturesResponse): ApiResponse => ({ ok: true, status: 200, body });
  const query = (keys: string) => new URLSearchParams({ keys });

  // Mutation: ask the worker for a live key's own text → a picture that moved to disk is never found.
  it('answers live keys from memory, reads moved ones and disk keys in one worker call, in key order', async () => {
    const MOVED = 'live:00000000-0000-4000-8000-000000000001';
    const GONE = 'live:00000000-0000-4000-8000-000000000002';
    const live = (ref: string, block: number): LivePicture =>
      ref === LIVE ? { mediaType: 'image/png', data: `live-${block}` } : ref === MOVED ? { disk: 'p4' } : null;
    const asked: string[] = [];
    const disk = async (keys: string): Promise<ApiResponse> => {
      asked.push(keys);
      return ok({
        pictures: keys
          .split(',')
          .map((key) =>
            key === 'p4.1' ? { key, mediaType: 'image/jpeg', data: 'disk-4.1' } : { key, error: 'not-found' },
          ),
      });
    };
    const keys = [`p2.0`, `${LIVE}.0`, `${MOVED}.1`, `${GONE}.0`, `p4.1`].join(',');
    expect(await answerPromptPictures(query(keys), live, disk)).toEqual(
      ok({
        pictures: [
          { key: 'p2.0', error: 'not-found' },
          { key: `${LIVE}.0`, mediaType: 'image/png', data: 'live-0' },
          { key: `${MOVED}.1`, mediaType: 'image/jpeg', data: 'disk-4.1' },
          { key: `${GONE}.0`, error: 'no-key' },
          { key: 'p4.1', mediaType: 'image/jpeg', data: 'disk-4.1' },
        ],
      }),
    );
    expect(asked).toEqual(['p2.0,p4.1']);
  });

  it('asks the worker nothing when every key is live; a bad key list is a 400', async () => {
    let calls = 0;
    const disk = async (): Promise<ApiResponse> => {
      calls += 1;
      return ok({ pictures: [] });
    };
    const answer = await answerPromptPictures(query(`${LIVE}.0`), () => null, disk);
    expect(answer).toEqual(ok({ pictures: [{ key: `${LIVE}.0`, error: 'no-key' }] }));
    expect(calls).toBe(0);
    expect(await answerPromptPictures(query('p1'), () => null, disk)).toMatchObject({ ok: false, status: 400 });
  });

  it("passes the worker's failure through when no key was answered here; else its keys are not found", async () => {
    const missing = async (): Promise<ApiResponse> => failure('E_NOT_FOUND', 'Session x not found');
    expect(await answerPromptPictures(query('p0.0'), () => null, missing)).toMatchObject({ ok: false, status: 404 });
    const live = (): LivePicture => ({ mediaType: 'image/png', data: 'here' });
    expect(await answerPromptPictures(query(`${LIVE}.0,p0.0`), live, missing)).toEqual(
      ok({
        pictures: [
          { key: `${LIVE}.0`, mediaType: 'image/png', data: 'here' },
          { key: 'p0.0', error: 'not-found' },
        ],
      }),
    );
  });
});

describe('GET /api/sessions/:id/prompt-pictures', () => {
  const T0 = 1_800_000_000_000;
  const WORK = '01a20000-0000-7000-8000-0000000000d1';
  const CHAT = '01c30000-0000-7000-8000-0000000000d2';
  const b64 = (text: string) => Buffer.from(text).toString('base64');
  const picture = (at: number, data: string, promptIndex: number): EventLine => ({
    at,
    update: {
      sessionUpdate: 'user_message_chunk',
      content: { type: 'image', data, mimeType: 'image/png' },
      _meta: { promptIndex },
    },
  });

  let base: string;
  let runtime: DashboardRuntime;
  let api: TestClient;

  beforeEach(() => {
    base = mkdtempSync(join(tmpdir(), 'dash-prompt-pictures-'));
    mkdirSync(join(base, 'agent-home'), { recursive: true });
    runtime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      tracesDir: join(base, 'traces'),
      modelsDir: join(base, 'models'),
      agentHome: join(base, 'agent-home'),
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        readEndpoint: async () => null,
        secrets: new MemorySecretStore(),
      },
    });
    api = createTestClient(runtime);
  });

  afterEach(async () => {
    await runtime.close();
    rmSync(base, { recursive: true, force: true });
  });

  async function get<T>(path: string): Promise<{ status: number; body: T }> {
    const res = await api.fetch(path);
    return { status: res.status, body: (await res.json()) as T };
  }

  /** Every picture key the session's detail shows, and the route's answer for them. */
  async function shownAndRead(id: string): Promise<{ keys: string[]; read: SessionPromptPicturesResponse }> {
    const { body } = await get<SessionDetailResponse>(`/api/sessions/${id}`);
    const keys = body.transcript.flatMap((e) =>
      e.kind === 'user' && e.picturesRef !== undefined
        ? (e.attachments ?? []).flatMap((a) => (a.kind === 'image' ? [pictureKey(e.picturesRef!, a.block!)] : []))
        : [],
    );
    const read = await get<SessionPromptPicturesResponse>(`/api/sessions/${id}/prompt-pictures?keys=${keys.join(',')}`);
    expect(read.status).toBe(200);
    return { keys, read: read.body };
  }

  // Mutation: read only the Chat home → a Work conversation's (and the Sessions tab's) pictures are a 404.
  it('serves the pictures the detail numbers, from the user’s agent home (Work) and the Chat home', async () => {
    writeSession(join(base, 'agent-home'), {
      id: WORK,
      cwd: '/Users/dev/proj',
      lines: [userLine(T0, 'fix this', 0), picture(T0 + 1, b64('work-0'), 0), picture(T0 + 2, b64('work-1'), 0)],
    });
    writeSession(join(base, 'chat', 'chat-agent'), {
      id: CHAT,
      cwd: join(base, 'chat', 'chat-workspace'),
      lines: [userLine(T0, 'hi', 0), userLine(T0 + 1, 'look', 1), picture(T0 + 2, b64('chat-1'), 1)],
    });
    const index = JSON.stringify({ version: 1, work: [{ id: WORK, createdAt: T0 }] });
    writeFileSync(join(base, 'chat', 'conversations.json'), index);
    expect(await shownAndRead(WORK)).toEqual({
      keys: ['p0.0', 'p0.1'],
      read: {
        pictures: [
          { key: 'p0.0', mediaType: 'image/png', data: b64('work-0') },
          { key: 'p0.1', mediaType: 'image/png', data: b64('work-1') },
        ],
      },
    });
    expect(await shownAndRead(CHAT)).toEqual({
      keys: ['p1.0'],
      read: { pictures: [{ key: 'p1.0', mediaType: 'image/png', data: b64('chat-1') }] },
    });
    expect(routeThreadFor('GET', `/api/sessions/${CHAT}/prompt-pictures`)).toBe('worker');
  });

  it('both picture routes read a session of Personal, from a paired device too, and its page does not', async () => {
    const read = (toolCallId: string, result: Record<string, unknown>): EventLine => ({
      at: T0 + 2,
      update: { toolCallId, ...result },
    });
    writeSession(join(base, 'chat', 'personal', 'agent'), {
      id: CHAT,
      cwd: join(base, 'chat', 'personal', 'workspace'),
      lines: [
        userLine(T0, 'look', 0),
        picture(T0 + 1, b64('sent-0'), 0),
        read('call_1', { sessionUpdate: 'tool_call', title: 'read_file', rawInput: { target_file: 'a.png' } }),
        read('call_1', {
          sessionUpdate: 'tool_call_update',
          status: 'completed',
          content: [{ type: 'content', content: { type: 'image', data: b64('read-0'), mimeType: 'image/png' } }],
        }),
      ],
    });
    runtime.context.chat!.livePicture = (id, _ref, block) =>
      id === CHAT ? { mediaType: 'image/png', data: b64(`held-${block}`) } : null;
    const device = createRemoteScopedRuntime(runtime);
    const keys = encodeURIComponent(`p0.0,${LIVE}.1`);
    for (const from of [runtime, device]) {
      const ask = (path: string) => from.call({ method: 'GET', path: `/api/sessions/${CHAT}${path}` });
      expect(await ask(`/prompt-pictures?keys=${keys}`)).toEqual({
        ok: true,
        status: 200,
        body: {
          pictures: [
            { key: 'p0.0', mediaType: 'image/png', data: b64('sent-0') },
            { key: `${LIVE}.1`, mediaType: 'image/png', data: b64('held-1') },
          ],
        },
      });
      expect(await ask('/pictures/call_1/0')).toEqual({
        ok: true,
        status: 200,
        body: { mediaType: 'image/png', data: b64('read-0') },
      });
      expect(await ask('')).toMatchObject({ ok: false, status: 404 });
    }
  });

  // Mutation: forward live keys to the worker as they are → the held picture is no-key → red.
  it('the transport answers a live key from the Chat service, and reads one that moved to disk on the worker', async () => {
    writeSession(join(base, 'agent-home'), {
      id: WORK,
      lines: [userLine(T0, 'fix this', 0), picture(T0 + 1, b64('work-0'), 0)],
    });
    const MOVED = 'live:00000000-0000-4000-8000-000000000001';
    const asked: Array<[string, string, number]> = [];
    const chat = runtime.context.chat!;
    chat.livePicture = (id, ref, block) => {
      asked.push([id, ref, block]);
      return ref === LIVE ? { mediaType: 'image/png', data: b64('held') } : { disk: 'p0' };
    };
    const keys = encodeURIComponent(`${LIVE}.2,${MOVED}.0`);
    expect(await get(`/api/sessions/${WORK}/prompt-pictures?keys=${keys}`)).toEqual({
      status: 200,
      body: {
        pictures: [
          { key: `${LIVE}.2`, mediaType: 'image/png', data: b64('held') },
          { key: `${MOVED}.0`, mediaType: 'image/png', data: b64('work-0') },
        ],
      },
    });
    expect(asked).toEqual([
      [WORK, LIVE, 2],
      [WORK, MOVED, 0],
    ]);
  });

  it('400 for a bad key or more than 8; 404 for an unknown session; a live key the host holds not is no-key', async () => {
    writeSession(join(base, 'agent-home'), { id: WORK, lines: [userLine(T0, 'fix this', 0)] });
    const path = (id: string, keys: string) => `/api/sessions/${id}/prompt-pictures?keys=${encodeURIComponent(keys)}`;
    expect((await get(path(WORK, 'p0'))).status).toBe(400);
    expect((await get(`/api/sessions/${WORK}/prompt-pictures`)).status).toBe(400);
    const nine = Array.from({ length: 9 }, (_, i) => `p0.${i}`).join(',');
    expect((await get(path(WORK, nine))).status).toBe(400);
    expect((await get(path(CHAT, 'p0.0'))).status).toBe(404);
    expect(await get(path(WORK, `p0.0,${LIVE}.0`))).toEqual({
      status: 200,
      body: {
        pictures: [
          { key: 'p0.0', error: 'not-found' },
          { key: `${LIVE}.0`, error: 'no-key' },
        ],
      },
    });
  });
});
