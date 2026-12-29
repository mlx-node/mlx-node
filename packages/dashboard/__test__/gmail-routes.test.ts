/**
 * The Gmail routes through the runtime: the state route, Connect (the reply and the host state carry the sign-in),
 * the exact body lists, a disconnected Send, and the Chat host state's `gmail` while no client is in the build.
 */

import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { MemoryGmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import type { GmailSignInReply, GmailState } from '../src/chat/gmail-account/types.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';

let runtime: DashboardRuntime | null = null;
const controls: Array<{ action: string; url?: string }> = [];

afterEach(async () => {
  await runtime?.close();
  runtime = null;
  controls.length = 0;
});

function start(client: { id: string; secret: string } | null, withControl = false): DashboardRuntime {
  const base = mkdtempSync(join(tmpdir(), 'mlx-gmail-routes-'));
  runtime = createDashboardRuntime({
    dbPath: ':memory:',
    inProcessWorker: true,
    tracesDir: join(base, 'traces'),
    modelsDir: join(base, 'models'),
    runtimeDir: join(base, 'runtime'),
    supervisorPath: join(base, 'supervisor.json'),
    agentHome: join(base, 'agent-home'),
    chat: {
      root: join(base, 'chat'),
      homeDir: join(base, 'home'),
      tempRoots: [],
      secrets: new MemorySecretStore(),
      readEndpoint: async () => null,
      gmail: {
        client,
        secrets: new MemoryGmailSecretStore(),
        fetch: () => Promise.reject(new TypeError('no network in tests')),
        oauthBase: 'http://127.0.0.1:9',
        gmailBase: 'http://127.0.0.1:8',
      },
    },
    ...(withControl ? { gmailControl: (m: { action: string; url?: string }) => controls.push(m) } : {}),
  });
  return runtime;
}

describe('Gmail routes', () => {
  it('answer unavailable with no client, also in the host state', async () => {
    const rt = start(null);
    const state = await rt.call({ method: 'GET', path: '/api/gmail' });
    expect(state).toMatchObject({ ok: true, body: { status: 'unavailable', accounts: [], signIn: null } });
    const connect = await rt.call({ method: 'POST', path: '/api/gmail/connect' });
    expect(connect).toMatchObject({ ok: false, code: 'E_UNAVAILABLE', reason: 'gmail-unavailable' });
    expect((await rt.context.chat!.state()).gmail.status).toBe('unavailable');
  });

  it('start a sign-in, open the browser through MAIN, and cancel it', async () => {
    const rt = start({ id: 'cid', secret: 'csecret' }, true);
    const reply = await rt.call({ method: 'POST', path: '/api/gmail/connect' });
    if (!reply.ok) throw new Error(reply.message);
    const body = reply.body as GmailSignInReply;
    expect(body.opened).toBe(true);
    expect(controls).toEqual([{ action: 'open', url: body.authUrl }]);
    expect(body.authUrl.startsWith('https://accounts.google.com/o/oauth2/v2/auth?')).toBe(true);
    expect(body.gmail.status).toBe('connecting');
    expect((await rt.context.chat!.state()).gmail.signIn?.authUrl).toBe(body.authUrl);
    const again = await rt.call({ method: 'POST', path: '/api/gmail/connect/open' });
    expect(again).toMatchObject({ ok: true, body: { authUrl: body.authUrl } });
    const cancel = await rt.call({ method: 'POST', path: '/api/gmail/connect/cancel' });
    expect((cancel as { body: GmailState }).body).toMatchObject({
      status: 'not-connected',
      lastSignIn: { purpose: 'connect', outcome: 'cancelled' },
    });
    const none = await rt.call({ method: 'POST', path: '/api/gmail/connect/open' });
    expect(none).toMatchObject({ ok: false, code: 'E_CONFLICT', reason: 'no-sign-in' });
  });

  it('say the page opens the link itself outside the app', async () => {
    const rt = start({ id: 'cid', secret: 'csecret' });
    const reply = await rt.call({ method: 'POST', path: '/api/gmail/connect' });
    expect(reply).toMatchObject({ ok: true, body: { opened: false } });
    await rt.call({ method: 'POST', path: '/api/gmail/connect/cancel' });
  });

  it('check bodies and ids, and refuse a Send while not connected', async () => {
    const rt = start({ id: 'cid', secret: 'csecret' });
    expect(await rt.call({ method: 'PUT', path: '/api/gmail/switches', body: {} })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'PUT', path: '/api/gmail/switches', body: { useInChat: 'yes' } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'PUT', path: '/api/gmail/switches', body: { useInChat: true } })).toMatchObject({
      code: 'E_CONFLICT',
      reason: 'not-connected',
    });
    expect(await rt.call({ method: 'PUT', path: '/api/gmail/switches', body: { useInPersonal: true } })).toMatchObject({
      code: 'E_CONFLICT',
      reason: 'not-connected',
    });
    expect(await rt.call({ method: 'PUT', path: '/api/gmail/switches', body: { useInPersonal: 1 } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'PUT', path: '/api/gmail/switches', body: { askBeforeWeb: 1 } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(await rt.call({ method: 'PUT', path: '/api/gmail/switches', body: { askBeforeWeb: false } })).toMatchObject({
      code: 'E_CONFLICT',
      reason: 'not-connected',
    });
    expect(await rt.call({ method: 'POST', path: '/api/gmail/connect', body: { x: 1 } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(
      await rt.call({ method: 'POST', path: '/api/gmail/connect', body: { account: 'sam@example.com' } }),
    ).toMatchObject({ code: 'E_CONFLICT', reason: 'not-connected' });
    expect(await rt.call({ method: 'POST', path: '/api/gmail/allow-send' })).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({ method: 'POST', path: '/api/gmail/allow-send', body: { account: 'sam@example.com' } }),
    ).toMatchObject({ code: 'E_CONFLICT', reason: 'not-connected' });
    expect(
      await rt.call({
        method: 'PUT',
        path: '/api/gmail/switches',
        body: { account: 'sam@example.com', useInChat: true },
      }),
    ).toMatchObject({ code: 'E_CONFLICT', reason: 'not-connected' });
    const send = '/api/gmail/conversations/conv-1/drafts/call_1/send';
    const from = { account: 'dana@example.com' };
    expect(await rt.call({ method: 'POST', path: send, body: { ...from, to: 'a@b.co', subject: 's' } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(
      await rt.call({ method: 'POST', path: send, body: { to: 'a@b.co', subject: 's', body: 'b' } }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({
        method: 'POST',
        path: send,
        body: { ...from, to: 'a@b.co', subject: 's', body: 'b', bcc: 'x@y.co' },
      }),
    ).toMatchObject({ code: 'E_BAD_REQUEST' });
    expect(
      await rt.call({ method: 'POST', path: send, body: { ...from, to: 'a@b.co', subject: 's', body: 'b' } }),
    ).toMatchObject({
      code: 'E_CONFLICT',
      reason: 'not-connected',
    });
    expect(
      await rt.call({ method: 'POST', path: '/api/gmail/conversations/a.b/drafts/call_1/send', body: {} }),
    ).toMatchObject({ code: 'E_NOT_FOUND' });
    expect(await rt.call({ method: 'GET', path: '/api/gmail/conversations/conv-1/drafts' })).toMatchObject({
      ok: true,
      body: { drafts: {} },
    });
    // No body: only the Disconnects still pending are finished; with none it changes nothing.
    expect(await rt.call({ method: 'POST', path: '/api/gmail/disconnect' })).toMatchObject({
      ok: true,
      body: { status: 'not-connected', cleanupPending: false },
    });
    expect(await rt.call({ method: 'POST', path: '/api/gmail/disconnect', body: { x: 1 } })).toMatchObject({
      code: 'E_BAD_REQUEST',
    });
    expect(
      await rt.call({ method: 'POST', path: '/api/gmail/disconnect', body: { account: 'dana@example.com' } }),
    ).toMatchObject({ code: 'E_CONFLICT', reason: 'not-connected' });
  });
});
