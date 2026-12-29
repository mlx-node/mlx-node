/**
 * The Gmail service against a fake Google (a stubbed `fetch`, no network) and a memory Keychain: Connect through the
 * real loopback listener, read only and Allow sending, refused, cancelled and timed-out sign-ins, `invalid_grant`, a
 * Keychain that does not answer, Send with reply headers and its record, Discard, Disconnect, quit, and redaction.
 */

import {
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it, vi } from 'vite-plus/test';

import { ApiError } from '../src/api/errors.js';
import { DRAFTS_MAX, draftsFileText, GmailDraftStore } from '../src/chat/gmail-account/drafts.js';
import { SCOPE_READ, SCOPE_SEND } from '../src/chat/gmail-account/oauth.js';
import { MemoryGmailSecretStore, type GmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import { GmailService, type GmailServiceOptions } from '../src/chat/gmail-account/service.js';
import {
  defaultGmailSettings,
  writeGmailSettings,
  type GmailAccountSettings,
} from '../src/chat/gmail-account/settings.js';
import type { GmailDraftRecord, GmailDraftsResponse } from '../src/chat/gmail-account/types.js';
import { redactText, REDACTED } from '../src/chat/redact.js';
import { CHAT_MODES, type ChatMode } from '../src/chat/types.js';

const OAUTH = 'http://127.0.0.1:9';
const GMAIL = 'http://127.0.0.1:8';
const CLIENT = { id: 'client-id.apps.googleusercontent.com', secret: 'GOCSPX-client-secret' };
const DANA = 'dana@example.com';
const DANA_ITEM = 'gmail:dana@example.com';

interface Call {
  path: string;
  form: URLSearchParams | null;
  json: Record<string, unknown> | null;
  auth: string | null;
}

class FakeGoogle {
  calls: Call[] = [];
  scope = `${SCOPE_READ} ${SCOPE_SEND}`;
  email = 'dana@example.com';
  refresh: 'ok' | 'invalid_grant' | 'down' = 'ok';
  /** While set, a refresh waits for it (or for the request's abort). */
  refreshGate: Promise<void> | null = null;
  /** While set, a code exchange waits for it (or for the request's abort). */
  exchangeGate: Promise<void> | null = null;
  /** While set, `messages.send` waits for it, then answers as `send` says. */
  sendGate: Promise<void> | null = null;
  /** `lost`: Gmail takes the message, but the answer never comes back. `refused`: a 400, it did not take it. */
  send: 'ok' | 'lost' | 'server-error' | 'refused' = 'ok';
  /** Messages Gmail took. */
  delivered = 0;
  revoke: 'ok' | 'down' = 'ok';
  /** The scope each access token was issued with: the profile answers by it. */
  readonly tokenScopes = new Map<string, string>();
  issued = 0;
  readonly fetch: typeof fetch = async (input, init) => {
    const url = new URL(input instanceof URL ? input.href : typeof input === 'string' ? input : input.url);
    const headers = new Headers(init?.headers);
    const type = headers.get('content-type') ?? '';
    const body = typeof init?.body === 'string' ? init.body : '';
    const call: Call = {
      path: `${url.pathname}${url.search}`,
      form: type.includes('x-www-form-urlencoded') ? new URLSearchParams(body) : null,
      json: type.includes('json') && body !== '' ? (JSON.parse(body) as Record<string, unknown>) : null,
      auth: headers.get('authorization'),
    };
    this.calls.push(call);
    const signal = init?.signal ?? null;
    const gate =
      call.form?.get('grant_type') === 'refresh_token'
        ? this.refreshGate
        : call.form?.get('grant_type') === 'authorization_code'
          ? this.exchangeGate
          : url.pathname === '/gmail/v1/users/me/messages/send'
            ? this.sendGate
            : null;
    if (gate !== null) await waitOrAbort(gate, signal);
    return this.answer(url, call);
  };

  private reply(status: number, body: unknown): Response {
    return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  }

  private answer(url: URL, call: Call): Response {
    if (url.origin === OAUTH && url.pathname === '/token') {
      const grant = call.form?.get('grant_type');
      if (grant === 'refresh_token') {
        if (this.refresh === 'down') throw new TypeError('fetch failed');
        if (this.refresh === 'invalid_grant') return this.reply(400, { error: 'invalid_grant' });
      }
      this.issued += 1;
      this.tokenScopes.set(`ya29.access-${this.issued}`, this.scope);
      return this.reply(200, {
        access_token: `ya29.access-${this.issued}`,
        expires_in: 3599,
        scope: this.scope,
        token_type: 'Bearer',
        ...(grant === 'authorization_code' ? { refresh_token: `1//refresh-${this.issued}` } : {}),
      });
    }
    if (url.origin === OAUTH && url.pathname === '/revoke') {
      if (this.revoke === 'down') throw new TypeError('fetch failed');
      return this.reply(200, {});
    }
    if (url.origin === GMAIL && url.pathname === '/gmail/v1/users/me/profile') {
      const scope = this.tokenScopes.get((call.auth ?? '').slice('Bearer '.length)) ?? '';
      return scope.includes(SCOPE_READ) ? this.reply(200, { emailAddress: this.email }) : this.reply(403, {});
    }
    if (url.origin === GMAIL && url.pathname === '/gmail/v1/users/me/threads/t1') {
      return this.reply(200, {
        id: 't1',
        messages: [
          { id: 'm1', payload: { headers: [{ name: 'Message-ID', value: '<m1@mail.example.com>' }] } },
          {
            id: 'm2',
            payload: {
              headers: [
                { name: 'Message-Id', value: '<m2@mail.example.com>' },
                { name: 'References', value: '<m1@mail.example.com>' },
              ],
            },
          },
        ],
      });
    }
    if (url.origin === GMAIL && url.pathname === '/gmail/v1/users/me/messages/send') {
      if (this.send === 'server-error') return this.reply(500, {});
      if (this.send === 'refused') return this.reply(400, {});
      this.delivered += 1;
      if (this.send === 'lost') throw new TypeError('socket hang up');
      return this.reply(200, {
        id: `sent${this.delivered}`,
        threadId: (call.json?.threadId as string | undefined) ?? 'newthread',
      });
    }
    return this.reply(404, {});
  }

  paths(): string[] {
    return this.calls.map((c) => c.path);
  }

  sends(): number {
    return this.calls.filter((c) => c.path === '/gmail/v1/users/me/messages/send').length;
  }
}

/** A gate a request waits at; an abort of the request ends the wait as a failed fetch, as the network would. */
function waitOrAbort(gate: Promise<void>, signal: AbortSignal | null): Promise<void> {
  if (signal === null) return gate;
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('aborted', 'AbortError'));
      return;
    }
    signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true });
    gate.then(resolve, reject);
  });
}

function opened(): { gate: Promise<void>; open: () => void } {
  let open = (): void => {};
  const gate = new Promise<void>((resolve) => {
    open = resolve;
  });
  return { gate, open };
}

async function until(check: () => boolean): Promise<void> {
  for (let i = 0; i < 400 && !check(); i++) await new Promise((resolve) => setTimeout(resolve, 5));
  expect(check()).toBe(true);
}

/** Every file under `root` that holds a Google token, or is named like the old token file. */
function tokensOnDisk(root: string): string[] {
  const found: string[] = [];
  for (const name of readdirSync(root, { recursive: true }).map(String)) {
    const path = join(root, name);
    if (name.endsWith('access-token')) found.push(name);
    // A settings write of a background refresh may rename its temp file away between the listing and the read.
    if (!existsSync(path) || name.endsWith('access-token')) continue;
    let text: string;
    try {
      if (!lstatSync(path).isFile()) continue;
      text = readFileSync(path, 'utf8');
    } catch {
      continue;
    }
    if (text.includes('ya29.')) found.push(name);
  }
  return found;
}

/** Resolves `promise`, or rejects when it takes longer than `ms`. */
function within<T>(promise: Promise<T>, ms: number): Promise<T> {
  return Promise.race([
    promise,
    new Promise<T>((_, reject) => setTimeout(() => reject(new Error(`still waiting after ${ms} ms`)), ms)),
  ]);
}

interface Harness {
  service: GmailService;
  google: FakeGoogle;
  secrets: GmailSecretStore & { value?: string | null };
  root: string;
  opened: string[];
  focused: number;
  served: number;
  /** The modes that each of them was for. */
  moved: Array<readonly ChatMode[]>;
}

function harness(
  over: Partial<GmailServiceOptions> = {},
  root = mkdtempSync(join(tmpdir(), 'mlx-gmail-svc-')),
): Harness {
  const google = new FakeGoogle();
  const secrets = new MemoryGmailSecretStore();
  const h: Harness = {
    service: undefined as unknown as GmailService,
    google,
    secrets,
    root,
    opened: [],
    focused: 0,
    served: 0,
    moved: [],
  };
  h.service = new GmailService({
    paths: {
      settings: join(root, 'gmail.json'),
      brokerDir: join(root, 'gmail'),
      drafts: join(root, 'drafts'),
    },
    client: CLIENT,
    secrets,
    fetch: google.fetch,
    oauthBase: OAUTH,
    gmailBase: GMAIL,
    openBrowser: (url) => h.opened.push(url),
    focusApp: () => {
      h.focused += 1;
    },
    keychainCallMs: 200,
    ...over,
  });
  h.service.attach({
    servedChanged: (modes) => {
      h.served += 1;
      h.moved.push(modes);
    },
    stateChanged: () => {},
  });
  return h;
}

/** The browser coming back to the listener with Google's answer. */
async function browserBack(authUrl: string, query: Record<string, string>): Promise<string> {
  const url = new URL(authUrl);
  const back = new URL(url.searchParams.get('redirect_uri')!);
  back.searchParams.set('state', url.searchParams.get('state')!);
  for (const [k, v] of Object.entries(query)) back.searchParams.set(k, v);
  return (await fetch(back)).text();
}

async function connected(h: Harness): Promise<void> {
  const reply = await h.service.connect('connect');
  await browserBack(reply.authUrl, { code: '4/code' });
}

async function reason(promise: Promise<unknown>): Promise<string | undefined> {
  const error = await promise.then(
    () => null,
    (e: unknown) => e,
  );
  expect(error).toBeInstanceOf(ApiError);
  return (error as ApiError).reason;
}

/** A settings entry of a connected account that can read and send, on for Chat and Work. */
function stored(email: string, over: Partial<GmailAccountSettings> = {}): GmailAccountSettings {
  return {
    email,
    scopes: [SCOPE_READ, SCOPE_SEND],
    checkedAt: null,
    useInChat: true,
    useInWork: true,
    useInPersonal: false,
    ended: false,
    cleanup: false,
    addedAt: 1,
    ...over,
  };
}

describe('Gmail unavailable', () => {
  it('without a client in this build', async () => {
    const h = harness({ client: null });
    expect((await h.service.read()).status).toBe('unavailable');
    expect(await reason(h.service.connect('connect'))).toBe('gmail-unavailable');
    expect(h.service.serves('chat')).toBe(false);
  });
});

describe('Connect', () => {
  it('opens the browser, takes the callback, and turns Gmail on for Chat, Work and Personal', async () => {
    const h = harness();
    const reply = await h.service.connect('connect');
    expect(reply.opened).toBe(true);
    expect(h.opened).toEqual([reply.authUrl]);
    expect(reply.gmail.status).toBe('connecting');
    expect(reply.gmail.signIn?.authUrl).toBe(reply.authUrl);
    expect((await h.service.connect('connect')).authUrl).toBe(reply.authUrl);
    expect((await h.service.reopen()).authUrl).toBe(reply.authUrl);

    const page = await browserBack(reply.authUrl, { code: '4/code' });
    expect(page).toContain('Gmail is connected to Portato');
    const state = await h.service.read();
    expect(state).toMatchObject({
      status: 'connected',
      accounts: [
        {
          email: 'dana@example.com',
          status: 'connected',
          canRead: true,
          canSend: true,
          useInChat: true,
          useInWork: true,
          useInPersonal: true,
        },
      ],
      signIn: null,
      lastSignIn: { purpose: 'connect', outcome: 'connected', account: DANA },
    });
    expect(h.focused).toBe(1);
    expect(h.served).toBeGreaterThan(0);
    expect(CHAT_MODES.map((mode) => h.service.serves(mode))).toEqual([true, true, true]);

    const exchange = h.google.calls.find((c) => c.form?.get('grant_type') === 'authorization_code')!;
    expect(exchange.form?.get('code')).toBe('4/code');
    expect(exchange.form?.get('code_verifier')).toHaveLength(43);
    expect(exchange.form?.get('redirect_uri')).toBe(new URL(reply.authUrl).searchParams.get('redirect_uri'));

    expect(await h.secrets.get(DANA_ITEM)).toBe('1//refresh-1');
    // No file holds the token: the host keeps it in memory and reads mail for mlx_gmail over its socket.
    await h.service.fresh();
    const endpoint = h.service.endpoint;
    expect(statSync(endpoint).isSocket()).toBe(true);
    expect(statSync(endpoint).mode & 0o777).toBe(0o600);
    expect(statSync(join(h.root, 'gmail')).mode & 0o777).toBe(0o700);
    expect(tokensOnDisk(h.root)).toEqual([]);
    const settings = readFileSync(join(h.root, 'gmail.json'), 'utf8');
    expect(settings).not.toContain('ya29');
    expect(settings).not.toContain('refresh');
    expect(settings).toContain('dana@example.com');
    await h.service.close();
    expect(h.service.endpoint).toBe('');
    expect(readdirSync(join(h.root, 'gmail'))).toEqual([]);
  });

  it('reads the granted scopes: read only, then Allow sending asks both scopes again', async () => {
    const h = harness();
    h.google.scope = SCOPE_READ;
    await connected(h);
    expect(await h.service.read()).toMatchObject({
      status: 'connected',
      accounts: [{ canRead: true, canSend: false }],
    });
    expect(
      await reason(h.service.send('conv1', 'call1', { account: DANA, to: 'sam@example.com', subject: 's', body: 'b' })),
    ).toBe('read-only');

    h.google.scope = `${SCOPE_READ} ${SCOPE_SEND}`;
    const allow = await h.service.connect('allow-send', DANA);
    const params = new URL(allow.authUrl).searchParams;
    expect(params.get('scope')).toBe(`${SCOPE_READ} ${SCOPE_SEND}`);
    expect(params.get('login_hint')).toBe('dana@example.com');
    expect(await browserBack(allow.authUrl, { code: '4/more' })).toContain('Portato can send your drafts now');
    expect(await h.service.read()).toMatchObject({
      accounts: [{ canSend: true }],
      lastSignIn: { purpose: 'allow-send', outcome: 'send-allowed', account: DANA },
    });
    await h.service.close();
  });

  it('ends refused, cancelled and timed out with nothing changed', async () => {
    const h = harness();
    const first = await h.service.connect('connect');
    expect(await browserBack(first.authUrl, { error: 'access_denied' })).toContain('Gmail was not connected');
    expect(await h.service.read()).toMatchObject({ status: 'not-connected', lastSignIn: { outcome: 'refused' } });

    const second = await h.service.connect('connect');
    expect((await h.service.cancel()).lastSignIn?.outcome).toBe('cancelled');
    await expect(browserBack(second.authUrl, { code: 'late' })).rejects.toThrow();

    const quick = harness({ signInMs: 30 });
    await quick.service.connect('connect');
    await new Promise((resolve) => setTimeout(resolve, 80));
    expect(await quick.service.read()).toMatchObject({ status: 'not-connected', lastSignIn: { outcome: 'timed-out' } });
    expect(await h.secrets.get(DANA_ITEM)).toBeNull();
  });
});

describe('Connect with no store to keep the token', () => {
  // Linux with no Secret Service on the session bus: every keyring call fails (`secrets.ts` pins the Secret Service).
  it('ends before the browser opens, as a keychain sign-in, and works once the store is back', async () => {
    const h = harness();
    const store = h.secrets as MemoryGmailSecretStore;
    store.down = true;
    const error = await h.service.connect('connect').then(
      () => null,
      (e: unknown) => e as ApiError,
    );
    expect(error).toBeInstanceOf(ApiError);
    expect([error?.code, error?.reason]).toEqual(['E_UNAVAILABLE', 'keychain-unavailable']);
    expect(h.opened).toEqual([]);
    expect(h.google.calls).toEqual([]);
    expect(await h.service.read()).toMatchObject({
      status: 'not-connected',
      signIn: null,
      lastSignIn: { purpose: 'connect', outcome: 'keychain' },
    });

    store.down = false;
    await connected(h);
    expect((await h.service.read()).status).toBe('connected');
    expect(store.probes).toBe(2);
    await h.service.close();
  });

  it('keeps a connected account as it is when Allow sending finds no store', async () => {
    const h = harness();
    h.google.scope = SCOPE_READ;
    await connected(h);
    (h.secrets as MemoryGmailSecretStore).down = true;
    expect(await reason(h.service.connect('allow-send', DANA))).toBe('keychain-unavailable');
    expect(h.opened).toHaveLength(1);
    expect(h.service.state()).toMatchObject({
      status: 'connected',
      accounts: [{ canRead: true, canSend: false }],
      signIn: null,
      lastSignIn: { purpose: 'allow-send', outcome: 'keychain' },
    });
    expect(h.service.serves('chat')).toBe(true);
    await h.service.close();
  });

  it('ends a store that does not answer within the bound the same way', async () => {
    const secrets = new MemoryGmailSecretStore();
    secrets.probe = () => new Promise(() => {});
    const h = harness({ secrets });
    expect(await reason(h.service.connect('connect'))).toBe('keychain-unavailable');
    expect(h.opened).toEqual([]);
  });
});

describe('tokens', () => {
  async function connectedRoot(): Promise<{ root: string; secrets: MemoryGmailSecretStore }> {
    const root = mkdtempSync(join(tmpdir(), 'mlx-gmail-svc-'));
    await writeGmailSettings(join(root, 'gmail.json'), {
      ...defaultGmailSettings(),
      accounts: [stored(DANA, { useInWork: false })],
    });
    const secrets = new MemoryGmailSecretStore();
    secrets.items.set(DANA_ITEM, '1//stored-refresh');
    return { root, secrets };
  }

  it('refreshes at start and before a session, and writes no token anywhere', async () => {
    const { root, secrets } = await connectedRoot();
    const h = harness({ secrets }, root);
    await h.service.fresh();
    expect(h.service.serves('chat')).toBe(true);
    expect(h.service.serves('work')).toBe(false);
    expect(h.service.secretNeedles()).toContain('ya29.access-1');
    expect(tokensOnDisk(root)).toEqual([]);
    const refresh = h.google.calls.find((c) => c.form?.get('grant_type') === 'refresh_token');
    expect(refresh?.form?.get('refresh_token')).toBe('1//stored-refresh');
    expect(refresh?.form?.get('client_secret')).toBe(CLIENT.secret);
    await h.service.fresh();
    expect(h.google.issued).toBe(1);
    await h.service.close();
  });

  it('close revokes every key and aborts a stalled refresh, well inside the desktop exit deadline', async () => {
    const { root, secrets } = await connectedRoot();
    let clock = Date.now();
    const h = harness({ secrets, now: () => clock }, root);
    await h.service.fresh();
    const key = h.service.issueKey('chat');
    expect(key).not.toBeNull();
    // Google stalls the next refresh for good; only the abort ends it.
    h.google.refreshGate = new Promise(() => {});
    clock += 55 * 60_000;
    const starting = h.service.fresh();
    await until(() => h.google.calls.filter((c) => c.form?.get('grant_type') === 'refresh_token').length === 2);
    const atClose = statSync(join(root, 'gmail.json')).mtimeMs;
    const closing = h.service.close();
    expect(h.service.serves('chat')).toBe(false);
    // The Control Panel exits 10 s after it asks; close must be done long before that.
    await within(closing, 1_000);
    await starting;
    expect(h.service.secretNeedles()).not.toContain(key);
    expect(h.service.issueKey('chat')).toBeNull();

    clock += 2 * 60 * 60_000;
    await h.service.fresh();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(h.google.calls.filter((c) => c.form?.get('grant_type') === 'refresh_token')).toHaveLength(2);
    expect(statSync(join(root, 'gmail.json')).mtimeMs).toBe(atClose);
    expect(tokensOnDisk(root)).toEqual([]);
  });

  it('ends access on invalid_grant: Gmail off, Keychain item gone, no key issued', async () => {
    const { root, secrets } = await connectedRoot();
    const h = harness({ secrets }, root);
    h.google.refresh = 'invalid_grant';
    await h.service.fresh();
    expect(await h.service.read()).toMatchObject({
      status: 'access-ended',
      accounts: [{ email: 'dana@example.com', status: 'access-ended', useInChat: false }],
    });
    expect(secrets.items.get(DANA_ITEM)).toBeUndefined();
    expect(h.service.issueKey('chat')).toBeNull();
    expect(h.service.serves('chat')).toBe(false);
  });

  it('reads as keychain-error while the Keychain does not answer', async () => {
    const { root } = await connectedRoot();
    const stuck: GmailSecretStore = {
      get: () => new Promise(() => {}),
      set: () => Promise.resolve(),
      delete: () => Promise.resolve(),
      probe: () => Promise.resolve(),
    };
    const h = harness({ secrets: stuck, retryMs: 60_000 }, root);
    expect((await h.service.read()).status).toBe('keychain-error');
    expect(h.service.serves('chat')).toBe(false);
    expect(await reason(h.service.send('c', 'k', { account: DANA, to: 'a@b.co', subject: 's', body: 'b' }))).toBe(
      'keychain-unavailable',
    );
    await h.service.close();
  });

  it('keeps every token as a redaction needle, also after it is replaced', async () => {
    const h = harness();
    await connected(h);
    const needles = h.service.secretNeedles();
    expect(needles).toEqual(expect.arrayContaining(['1//refresh-1', 'ya29.access-1', CLIENT.secret]));
    await h.service.disconnect(DANA);
    const after = h.service.secretNeedles();
    expect(after).toEqual(expect.arrayContaining(['1//refresh-1', 'ya29.access-1']));
    expect(redactText('token ya29.access-1 and 1//refresh-1', after)).toBe(`token ${REDACTED} and ${REDACTED}`);
  });
});

describe('Send, Discard, Disconnect', () => {
  it('sends a reply with the thread headers and records it', async () => {
    const h = harness();
    await connected(h);
    const reply = await h.service.send('conv-1', 'call_7', {
      account: DANA,
      to: 'Sam Ortiz <sam@example.com>',
      subject: 'Re: Design review',
      body: 'Thursday works.',
      threadId: 't1',
    });
    expect(reply.draft).toEqual({
      state: 'sent',
      account: DANA,
      messageId: 'sent1',
      threadId: 't1',
      to: 'Sam Ortiz <sam@example.com>',
      cc: '',
      subject: 'Re: Design review',
      body: 'Thursday works.',
      at: expect.any(Number),
    });
    const send = h.google.calls.find((c) => c.path === '/gmail/v1/users/me/messages/send')!;
    expect(send.auth).toBe('Bearer ya29.access-1');
    expect(send.json?.threadId).toBe('t1');
    const raw = Buffer.from(send.json?.raw as string, 'base64url').toString('utf8');
    expect(raw).toContain('In-Reply-To: <m2@mail.example.com>\r\n');
    expect(raw).toContain('References: <m1@mail.example.com>\r\n <m2@mail.example.com>\r\n');
    expect(raw).toContain('To: "Sam Ortiz" <sam@example.com>\r\n');
    expect(raw).toContain('From: dana@example.com\r\n');
    expect(h.google.paths().some((p) => p.startsWith('/gmail/v1/users/me/threads/t1?format=metadata'))).toBe(true);

    expect(await h.service.draftsOf('conv-1')).toEqual({ drafts: { call_7: reply.draft } });
    expect(
      await reason(h.service.send('conv-1', 'call_7', { account: DANA, to: 'a@b.co', subject: 's', body: 'b' })),
    ).toBe('already-sent');
    expect(await reason(h.service.discard('conv-1', 'call_7'))).toBe('already-sent');

    const discarded = await h.service.discard('conv-1', 'call_8');
    expect(discarded.draft.state).toBe('discarded');
    expect(
      await reason(h.service.send('conv-1', 'call_8', { account: DANA, to: 'a@b.co', subject: 's', body: 'b' })),
    ).toBe('discarded');
    expect(
      await reason(
        h.service.send('conv-1', 'call_9', { account: DANA, to: 'a@b.co\r\nBcc: x@y.co', subject: 's', body: 'b' }),
      ),
    ).toBe('bad-address');

    await h.service.forgetConversation('conv-1');
    expect(await h.service.draftsOf('conv-1')).toEqual({ drafts: {} });
    await h.service.close();
  });

  it('keeps what was sent, as the person edited it, for a reload', async () => {
    const h = harness();
    await connected(h);
    const input = {
      account: DANA,
      to: 'sam@example.com',
      cc: 'kim@example.com',
      subject: 'Edited',
      body: 'The text I changed.\n',
    };
    await h.service.send('conv-2', 'call_1', input);
    const again = harness({ secrets: h.secrets }, h.root);
    const { drafts } = await again.service.draftsOf('conv-2');
    expect(drafts.call_1).toMatchObject({ state: 'sent', ...input });
    await h.service.close();
  });

  it('turns the switches, and the keys of a mode turned off are revoked at once', async () => {
    const h = harness();
    await connected(h);
    await h.service.fresh();
    const chat = h.service.issueKey('chat')!;
    const work = h.service.issueKey('work')!;
    const served = h.served;
    await h.service.setSwitches({ useInChat: false });
    expect(h.served).toBe(served + 1);
    expect(h.service.secretNeedles()).not.toContain(chat);
    expect(h.service.secretNeedles()).toContain(work);
    expect(h.service.issueKey('chat')).toBeNull();
    const off = await h.service.setSwitches({ useInWork: false });
    expect(off).toMatchObject({ accounts: [{ useInChat: false, useInWork: false }] });
    expect(h.service.secretNeedles()).not.toContain(work);
    await h.service.setSwitches({ useInWork: true });
    expect(h.service.issueKey('work')).not.toBeNull();
    expect(h.service.issueKey('chat')).toBeNull();

    const personal = h.service.issueKey('personal')!;
    const before = h.served;
    expect(await h.service.setSwitches({ useInPersonal: false })).toMatchObject({
      accounts: [{ useInWork: true, useInPersonal: false }],
    });
    expect(h.served).toBe(before + 1);
    expect(h.service.secretNeedles()).not.toContain(personal);
    expect(h.service.issueKey('personal')).toBeNull();
    await h.service.close();
  });

  it('tells which modes a switch changed, and no other one', async () => {
    const h = harness();
    await connected(h);
    expect(h.moved).toEqual([['chat', 'work', 'personal']]);
    await h.service.setSwitches({ useInPersonal: false });
    await h.service.setSwitches({ useInPersonal: true });
    await h.service.setSwitches({ useInChat: false, useInWork: false });
    expect(h.moved.slice(1)).toEqual([['personal'], ['personal'], ['chat', 'work']]);
    await h.service.close();
  });

  it('says why Personal has no mail: off, not known yet, or no sign-in', async () => {
    const h = harness();
    expect(h.service.gap('personal')).toBe('unknown');
    await h.service.start();
    // No account at all.
    expect(h.service.gap('personal')).toBe('no-access');
    await connected(h);
    await h.service.setSwitches({ useInPersonal: false });
    expect(h.service.gap('personal')).toBe('off');
    await h.service.close();

    const locked = harness({ retryMs: 60_000 });
    writeFileSync(
      join(locked.root, 'gmail.json'),
      JSON.stringify({ version: 2, askBeforeWeb: true, accounts: [stored(DANA, { useInPersonal: true })] }),
    );
    vi.spyOn(locked.secrets, 'get').mockRejectedValue(new Error('locked'));
    await locked.service.start();
    expect([locked.service.serves('personal'), locked.service.gap('personal')]).toEqual([false, 'unknown']);
    expect(locked.service.gap('chat')).toBe('unknown');
    await locked.service.close();

    const ended = harness({}, locked.root);
    // The keychain answers, and has no sign-in of this account any more.
    await ended.service.start();
    expect([ended.service.serves('personal'), ended.service.gap('personal')]).toEqual([false, 'no-access']);
    await ended.service.close();
  });

  it('is off for Personal when the file of an account says nothing of it', async () => {
    const h = harness();
    const { useInPersonal: _none, ...account } = stored(DANA);
    writeFileSync(join(h.root, 'gmail.json'), JSON.stringify({ version: 2, askBeforeWeb: true, accounts: [account] }));
    await h.secrets.set(DANA_ITEM, '1//refresh');
    await h.service.fresh();
    expect(CHAT_MODES.map((mode) => h.service.serves(mode))).toEqual([true, true, false]);
    expect((await h.service.read()).accounts).toMatchObject([{ useInPersonal: false }]);
    await h.service.close();
  });

  it('disconnects: revoke, Keychain item, keys and settings go', async () => {
    const h = harness();
    await connected(h);
    await h.service.fresh();
    const key = h.service.issueKey('chat')!;
    const state = await h.service.disconnect(DANA);
    expect(h.service.secretNeedles()).not.toContain(key);
    expect(state).toMatchObject({ status: 'not-connected', accounts: [], cleanupPending: false });
    const revoke = h.google.calls.find((c) => c.path === '/revoke');
    expect(revoke?.form?.get('token')).toBe('1//refresh-1');
    expect(await h.secrets.get(DANA_ITEM)).toBeNull();
    expect(JSON.parse(readFileSync(join(h.root, 'gmail.json'), 'utf8'))).toEqual({
      version: 2,
      askBeforeWeb: true,
      accounts: [],
    });
    expect(await reason(h.service.send('c', 'k', { account: DANA, to: 'a@b.co', subject: 's', body: 'b' }))).toBe(
      'not-connected',
    );
  });
});

describe('Ask before web search', () => {
  it('is on by default; Always allow turns it off, saved, and a new run reads it', async () => {
    const h = harness();
    await connected(h);
    expect((await h.service.read()).askBeforeWeb).toBe(true);
    expect(h.service.asksBeforeWeb()).toBe(true);
    expect((await h.service.allowWebAlways()).askBeforeWeb).toBe(false);
    expect(h.service.asksBeforeWeb()).toBe(false);
    expect(JSON.parse(readFileSync(join(h.root, 'gmail.json'), 'utf8'))).toMatchObject({ askBeforeWeb: false });
    await h.service.close();

    const again = harness({ secrets: h.secrets }, h.root);
    expect((await again.service.read()).askBeforeWeb).toBe(false);
    expect(again.service.asksBeforeWeb()).toBe(false);
    await again.service.close();
  });

  it('the switch turns it on and off; Disconnect and a new Connect set it on again', async () => {
    const h = harness();
    await connected(h);
    expect(await h.service.setSwitches({ askBeforeWeb: false })).toMatchObject({
      askBeforeWeb: false,
      accounts: [{ useInChat: true }],
    });
    expect(await h.service.setSwitches({ askBeforeWeb: true })).toMatchObject({ askBeforeWeb: true });
    await h.service.allowWebAlways();
    expect((await h.service.disconnect(DANA)).askBeforeWeb).toBe(true);
    expect(h.service.asksBeforeWeb()).toBe(true);
    expect(JSON.parse(readFileSync(join(h.root, 'gmail.json'), 'utf8'))).toMatchObject({ askBeforeWeb: true });

    // Always allow while disconnected: the next Connect still starts with the checks on.
    await h.service.allowWebAlways();
    expect(h.service.asksBeforeWeb()).toBe(false);
    await connected(h);
    expect((await h.service.read()).askBeforeWeb).toBe(true);
    await h.service.close();
  });

  it('a save that fails leaves it on', async () => {
    const h = harness();
    await connected(h);
    const file = join(h.root, 'gmail.json');
    rmSync(file);
    mkdirSync(file);
    await expect(h.service.allowWebAlways()).rejects.toBeInstanceOf(ApiError);
    expect(h.service.asksBeforeWeb()).toBe(true);
    await h.service.close();
  });
});

describe('Allow sending with another account', () => {
  it('keeps the connected account when Google grants send only (no profile to compare)', async () => {
    const h = harness();
    h.google.scope = SCOPE_READ;
    await connected(h);
    // Google does not merge scopes for a desktop app: the new grant holds only what this consent gave.
    h.google.scope = SCOPE_SEND;
    h.google.email = 'eve@example.com';
    const allow = await h.service.connect('allow-send', DANA);
    expect(await browserBack(allow.authUrl, { code: '4/eve' })).toContain('Gmail was not connected');
    expect(h.service.state()).toMatchObject({
      status: 'connected',
      accounts: [{ email: 'dana@example.com', canRead: true, canSend: false }],
      lastSignIn: { purpose: 'allow-send' },
    });
    expect(h.service.state().lastSignIn?.outcome).not.toBe('send-allowed');
    expect(await h.secrets.get(DANA_ITEM)).toBe('1//refresh-1');
    expect(JSON.parse(readFileSync(join(h.root, 'gmail.json'), 'utf8')).accounts[0].scopes).toEqual([SCOPE_READ]);
    await h.service.close();
  });

  it('ends wrong-account when the new grant reads another profile, and nothing changes', async () => {
    const h = harness();
    h.google.scope = SCOPE_READ;
    await connected(h);
    h.google.scope = `${SCOPE_READ} ${SCOPE_SEND}`;
    h.google.email = 'eve@example.com';
    const allow = await h.service.connect('allow-send', DANA);
    await browserBack(allow.authUrl, { code: '4/eve' });
    expect(h.service.state()).toMatchObject({
      accounts: [{ email: 'dana@example.com', canSend: false }],
      lastSignIn: { purpose: 'allow-send', outcome: 'wrong-account', account: DANA },
    });
    expect(await h.secrets.get(DANA_ITEM)).toBe('1//refresh-1');
    await h.service.close();
  });

  it('takes the scopes Google granted, not the ones asked for', async () => {
    const h = harness();
    h.google.scope = SCOPE_READ;
    await connected(h);
    h.google.scope = `${SCOPE_READ} ${SCOPE_SEND}`;
    const allow = await h.service.connect('allow-send', DANA);
    await browserBack(allow.authUrl, { code: '4/dana' });
    expect(h.service.state()).toMatchObject({ accounts: [{ canSend: true }], lastSignIn: { outcome: 'send-allowed' } });
    expect(await h.secrets.get(DANA_ITEM)).toBe('1//refresh-2');
    await h.service.close();
  });
});

describe('Cancel while Google answers', () => {
  it('a Cancel during the token exchange ends the sign-in at once and nothing is written', async () => {
    const h = harness();
    const exchange = opened();
    h.google.exchangeGate = exchange.gate;
    const reply = await h.service.connect('connect');
    const page = browserBack(reply.authUrl, { code: '4/code' }).catch(() => 'gone');
    await until(() => h.google.calls.some((c) => c.form?.get('grant_type') === 'authorization_code'));
    const cancelled = h.service.cancel();
    setTimeout(exchange.open, 30);
    expect(await within(cancelled, 1_000)).toMatchObject({
      status: 'not-connected',
      signIn: null,
      lastSignIn: { purpose: 'connect', outcome: 'cancelled' },
    });
    await page;
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(h.service.state()).toMatchObject({ status: 'not-connected', lastSignIn: { outcome: 'cancelled' } });
    expect(await h.secrets.get(DANA_ITEM)).toBeNull();
    expect(tokensOnDisk(h.root)).toEqual([]);
    expect(h.service.serves('chat')).toBe(false);
    await h.service.close();
  });
});

describe('Send that may have reached Gmail', () => {
  it('a lost answer leaves the draft unknown: no Try again, no Discard, until it is marked as not sent', async () => {
    const h = harness();
    await connected(h);
    h.google.send = 'lost';
    const input = { account: DANA, to: 'sam@example.com', subject: 'Plan', body: 'Thursday.' };
    expect(await reason(h.service.send('conv-u', 'call_1', input))).toBe('delivery-unknown');
    expect(h.google.delivered).toBe(1);
    expect((await h.service.draftsOf('conv-u')).drafts.call_1).toMatchObject({ state: 'unknown', ...input });

    h.google.send = 'ok';
    expect(await reason(h.service.send('conv-u', 'call_1', input))).toBe('delivery-unknown');
    expect(await reason(h.service.discard('conv-u', 'call_1'))).toBe('delivery-unknown');
    expect(h.google.sends()).toBe(1);

    expect((await h.service.markNotSent('conv-u', 'call_1')).gmail.status).toBe('connected');
    expect((await h.service.draftsOf('conv-u')).drafts.call_1).toBeUndefined();
    expect((await h.service.send('conv-u', 'call_1', input)).draft.state).toBe('sent');
    expect(h.google.sends()).toBe(2);
    expect(await reason(h.service.markNotSent('conv-u', 'call_1'))).toBe('already-sent');
    await h.service.close();
  });

  it('a 5xx answer is unknown too; a refusal opens the draft again', async () => {
    const h = harness();
    await connected(h);
    h.google.send = 'server-error';
    expect(
      await reason(h.service.send('conv-v', 'call_1', { account: DANA, to: 'a@b.co', subject: 's', body: 'b' })),
    ).toBe('delivery-unknown');
    expect((await h.service.draftsOf('conv-v')).drafts.call_1?.state).toBe('unknown');
    await h.service.close();
  });

  it('a sent record that cannot be saved leaves it unknown, never sendable again', async () => {
    const h = harness();
    await connected(h);
    const put = Object.getOwnPropertyDescriptor(GmailDraftStore.prototype, 'put')!.value as (
      this: GmailDraftStore,
      ...args: Parameters<GmailDraftStore['put']>
    ) => Promise<void>;
    const spy = vi.spyOn(GmailDraftStore.prototype, 'put').mockImplementation(function (
      this: GmailDraftStore,
      id,
      call,
      rec,
    ) {
      return rec.state === 'sent' ? Promise.reject(new Error('disk full')) : put.call(this, id, call, rec);
    });
    try {
      const input = { account: DANA, to: 'sam@example.com', subject: 'Plan', body: 'Thursday.' };
      expect((await h.service.send('conv-w', 'call_1', input)).draft.state).toBe('sent');
      expect(await reason(h.service.send('conv-w', 'call_1', input))).toBe('delivery-unknown');
      expect(h.google.sends()).toBe(1);
    } finally {
      spy.mockRestore();
    }
    await h.service.close();
  });

  it('a record that cannot be saved before the request stops the Send', async () => {
    const h = harness();
    await connected(h);
    const spy = vi.spyOn(GmailDraftStore.prototype, 'put').mockRejectedValue(new Error('disk full'));
    try {
      const error = await h.service
        .send('conv-x', 'call_1', { account: DANA, to: 'a@b.co', subject: 's', body: 'b' })
        .then(
          () => null,
          (e: unknown) => e as ApiError,
        );
      expect(error).toBeInstanceOf(ApiError);
      expect(h.google.sends()).toBe(0);
    } finally {
      spy.mockRestore();
    }
    await h.service.close();
  });
});

describe('A conversation at the most draft records', () => {
  it('keeps a sent draft from being sent again, and sends or discards no draft without a record', async () => {
    const h = harness();
    await connected(h);
    const drafts: Record<string, GmailDraftRecord> = {
      call_0: { state: 'sent', account: DANA, messageId: 'm0', threadId: 't0', to: 'sam@example.com', at: 1 },
      call_1: { state: 'unknown', account: DANA, to: 'sam@example.com', at: 2 },
    };
    for (let i = 2; i < DRAFTS_MAX; i++) drafts[`call_${i}`] = { state: 'discarded', at: i };
    mkdirSync(join(h.root, 'drafts'), { recursive: true });
    writeFileSync(join(h.root, 'drafts', 'conv-f.json'), draftsFileText(drafts));
    const input = { account: DANA, to: 'sam@example.com', subject: 's', body: 'b' };

    expect(await reason(h.service.send('conv-f', 'call_new', input))).toBe('drafts-full');
    expect(await reason(h.service.discard('conv-f', 'call_new'))).toBe('drafts-full');
    expect(h.google.sends()).toBe(0);
    expect(await reason(h.service.send('conv-f', 'call_0', input))).toBe('already-sent');
    const records = (await h.service.draftsOf('conv-f')).drafts;
    expect(Object.keys(records)).toHaveLength(DRAFTS_MAX);
    expect(records.call_0?.state).toBe('sent');

    // Mark as not sent frees a record: a draft that has none can be sent again.
    await h.service.markNotSent('conv-f', 'call_1');
    expect((await h.service.send('conv-f', 'call_new', input)).draft.state).toBe('sent');
    expect(h.google.sends()).toBe(1);
    await h.service.close();
  });
});

describe('A records file that does not read', () => {
  const cases: Array<[string, (path: string) => void]> = [
    ['bad JSON', (path) => writeFileSync(path, '{"v":1,"drafts":{"call_0":{"state":"sent"')],
    ['too big', (path) => writeFileSync(path, Buffer.alloc(16 * 1024 * 1024 + 1, 0x20))],
    ['a folder', (path) => mkdirSync(path)],
  ];

  it.each(cases)('%s: no Send, Discard, Mark as not sent or drafts read, and the file stays', async (_, make) => {
    const h = harness();
    await connected(h);
    mkdirSync(join(h.root, 'drafts'), { recursive: true });
    const path = join(h.root, 'drafts', 'conv-b.json');
    make(path);
    const before = statSync(path).isFile() ? readFileSync(path) : null;
    const input = { account: DANA, to: 'sam@example.com', subject: 's', body: 'b' };

    expect(await reason(h.service.send('conv-b', 'call_0', input))).toBe('drafts-unreadable');
    expect(await reason(h.service.discard('conv-b', 'call_0'))).toBe('drafts-unreadable');
    expect(await reason(h.service.markNotSent('conv-b', 'call_0'))).toBe('drafts-unreadable');
    expect(await reason(h.service.draftsOf('conv-b'))).toBe('drafts-unreadable');
    expect(h.google.sends()).toBe(0);
    if (before === null) expect(statSync(path).isDirectory()).toBe(true);
    else expect(readFileSync(path).equals(before)).toBe(true);
    // The send hold of the refused Send is gone: nothing holds the draft.
    expect(await reason(h.service.send('conv-b', 'call_0', input))).toBe('drafts-unreadable');
    await h.service.close();
  });

  it('a missing file is no records, and a deleted conversation takes an unreadable file with it', async () => {
    const h = harness();
    await connected(h);
    expect((await h.service.draftsOf('conv-n')).drafts).toEqual({});
    mkdirSync(join(h.root, 'drafts'), { recursive: true });
    writeFileSync(join(h.root, 'drafts', 'conv-n.json'), 'not json');
    await h.service.forgetConversation('conv-n');
    expect(existsSync(join(h.root, 'drafts', 'conv-n.json'))).toBe(false);
    await h.service.close();
  });
});

describe('Send and Discard of one draft', () => {
  it("a Discard in the same moment as a Send loses with a conflict, and the record is the Send's", async () => {
    const h = harness();
    await connected(h);
    const input = { account: DANA, to: 'sam@example.com', subject: 's', body: 'b' };
    const [sent, discarded] = await Promise.allSettled([
      h.service.send('conv-r', 'call_1', input),
      h.service.discard('conv-r', 'call_1'),
    ]);
    expect(sent.status).toBe('fulfilled');
    expect(discarded.status).toBe('rejected');
    expect(((discarded as PromiseRejectedResult).reason as ApiError).reason).toBe('sending');
    expect((await h.service.draftsOf('conv-r')).drafts.call_1?.state).toBe('sent');
    await h.service.close();
  });

  it('a Send in the same moment as a Discard loses, and nothing is sent', async () => {
    const h = harness();
    await connected(h);
    const [discarded, sent] = await Promise.allSettled([
      h.service.discard('conv-s', 'call_1'),
      h.service.send('conv-s', 'call_1', { account: DANA, to: 'sam@example.com', subject: 's', body: 'b' }),
    ]);
    expect(discarded.status).toBe('fulfilled');
    expect(((sent as PromiseRejectedResult).reason as ApiError).reason).toBe('discarding');
    expect(h.google.sends()).toBe(0);
    expect((await h.service.draftsOf('conv-s')).drafts.call_1?.state).toBe('discarded');
    await h.service.close();
  });

  it('a Send in flight reads as sending in the drafts route', async () => {
    const h = harness();
    await connected(h);
    const gate = opened();
    h.google.sendGate = gate.gate;
    const sending = h.service.send('conv-t', 'call_1', {
      account: DANA,
      to: 'sam@example.com',
      subject: 's',
      body: 'b',
    });
    await until(() => h.google.sends() === 1);
    expect((await h.service.draftsOf('conv-t')).drafts.call_1?.state).toBe('sending');
    expect(await reason(h.service.discard('conv-t', 'call_1'))).toBe('sending');
    gate.open();
    expect((await sending).draft.state).toBe('sent');
    await h.service.close();
  });

  it('the end of a Send is pushed with the state, after its hold is gone, so a page reads the record again', async () => {
    const h = harness();
    await connected(h);
    const reads: Array<Promise<GmailDraftsResponse>> = [];
    h.service.attach({
      servedChanged: () => {},
      stateChanged: () => {
        reads.push(h.service.draftsOf('conv-p'));
      },
    });
    const ended = h.service.state().sendsEnded;
    const input = { account: DANA, to: 'sam@example.com', subject: 's', body: 'b' };

    const gate = opened();
    h.google.sendGate = gate.gate;
    const sending = h.service.send('conv-p', 'call_1', input);
    await until(() => h.google.sends() === 1);
    expect((await h.service.draftsOf('conv-p')).drafts.call_1?.state).toBe('sending');
    // A refused Discard of the held draft is not the end of a Send.
    expect(await reason(h.service.discard('conv-p', 'call_1'))).toBe('sending');
    expect(h.service.state().sendsEnded).toBe(ended);
    reads.length = 0;
    gate.open();
    await sending;
    expect(h.service.state().sendsEnded).toBe(ended + 1);
    expect(reads).toHaveLength(1);
    expect((await reads[0]!).drafts.call_1?.state).toBe('sent');

    // Gmail refuses: the record goes, the draft is open again, and that end is pushed too.
    h.google.sendGate = null;
    h.google.send = 'refused';
    reads.length = 0;
    expect(await reason(h.service.send('conv-p', 'call_2', input))).toBe('refused');
    expect(h.service.state().sendsEnded).toBe(ended + 2);
    expect(reads).toHaveLength(1);
    expect((await reads[0]!).drafts.call_2).toBeUndefined();
    await h.service.close();
  });
});

describe('A draft in a conversation and its forks', () => {
  const input = { account: DANA, to: 'sam@example.com', subject: 'Plan', body: 'Thursday.' };

  /** `orig`, its fork `copy`, and the fork of that one, `copy2`; `remove` deletes one as the Chat service does. */
  async function line(root?: string): Promise<Harness & { remove: (id: string) => Promise<void> }> {
    const parents = new Map<string, string | null>([
      ['orig', null],
      ['copy', 'orig'],
      ['copy2', 'copy'],
      ['other', null],
    ]);
    const h = harness({}, root);
    h.service.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      forks: () => ({ parents, forking: [] }),
    });
    await connected(h);
    return Object.assign(h, {
      remove: async (id: string): Promise<void> => {
        await h.service.leaveConversation(id);
        parents.delete(id);
        await h.service.forgetConversation(id);
      },
    });
  }
  const states = async (h: Harness, id: string): Promise<Record<string, string>> =>
    Object.fromEntries(Object.entries((await h.service.draftsOf(id)).drafts).map(([call, r]) => [call, r.state]));

  it('a fork shows what became of a sent, an unknown and a discarded draft, and sends none of them again', async () => {
    const h = await line();
    await h.service.send('orig', 'call_s', input);
    h.google.send = 'lost';
    expect(await reason(h.service.send('orig', 'call_u', input))).toBe('delivery-unknown');
    h.google.send = 'ok';
    await h.service.discard('orig', 'call_d');
    const sends = h.google.sends();

    const sent = (await h.service.draftsOf('orig')).drafts.call_s;
    expect(sent).toMatchObject({ state: 'sent', messageId: 'sent1', ...input });
    for (const id of ['copy', 'copy2']) {
      expect(await states(h, id)).toEqual({ call_s: 'sent', call_u: 'unknown', call_d: 'discarded' });
      expect((await h.service.draftsOf(id)).drafts.call_s).toEqual(sent);
      expect(await reason(h.service.send(id, 'call_s', input))).toBe('already-sent');
      expect(await reason(h.service.send(id, 'call_u', input))).toBe('delivery-unknown');
      expect(await reason(h.service.send(id, 'call_d', input))).toBe('discarded');
      expect(await reason(h.service.discard(id, 'call_s'))).toBe('already-sent');
      expect(await reason(h.service.discard(id, 'call_u'))).toBe('delivery-unknown');
      expect(await reason(h.service.markNotSent(id, 'call_s'))).toBe('already-sent');
    }
    expect(h.google.sends()).toBe(sends);
    expect(await states(h, 'other')).toEqual({});
    await h.service.close();
  });

  it.each([
    ['the copy', 'copy', 'orig'],
    ['the original', 'orig', 'copy'],
    ['a fork of the fork', 'copy2', 'orig'],
  ])('a Send from %s after the fork is refused everywhere else', async (_, from, to) => {
    const h = await line();
    await h.service.send(from, 'call_1', input);
    expect(await states(h, to)).toEqual({ call_1: 'sent' });
    expect(await reason(h.service.send(to, 'call_1', input))).toBe('already-sent');
    expect(h.google.delivered).toBe(1);
    await h.service.close();
  });

  it('two Sends of one draft at the same moment: one goes, and the other conversation reads it as sending', async () => {
    const h = await line();
    const gate = opened();
    h.google.sendGate = gate.gate;
    const first = h.service.send('copy', 'call_1', input);
    expect(await reason(h.service.send('orig', 'call_1', input))).toBe('sending');
    await until(() => h.google.sends() === 1);
    expect(await states(h, 'orig')).toEqual({ call_1: 'sending' });
    expect(await states(h, 'other')).toEqual({});
    expect(await reason(h.service.discard('copy2', 'call_1'))).toBe('sending');
    gate.open();
    await first;
    expect(await states(h, 'orig')).toEqual({ call_1: 'sent' });
    expect(h.google.delivered).toBe(1);
    await h.service.close();
  });

  it('Mark as not sent opens the draft in every conversation of the line, for one Send', async () => {
    const h = await line();
    h.google.send = 'lost';
    expect(await reason(h.service.send('orig', 'call_1', input))).toBe('delivery-unknown');
    h.google.send = 'ok';
    await h.service.markNotSent('copy', 'call_1');
    expect(await states(h, 'orig')).toEqual({});
    await h.service.send('copy', 'call_1', input);
    expect(await reason(h.service.send('orig', 'call_1', input))).toBe('already-sent');
    await h.service.close();
  });

  it('a deleted original and a deleted fork leave what they sent to the rest of the line', async () => {
    const h = await line();
    await h.service.send('orig', 'call_1', input);
    await h.service.send('copy', 'call_2', input);
    await h.remove('copy');
    expect(await states(h, 'orig')).toEqual({ call_1: 'sent', call_2: 'sent' });
    await h.remove('orig');
    expect(await states(h, 'copy2')).toEqual({ call_1: 'sent', call_2: 'sent' });
    expect(await reason(h.service.send('copy2', 'call_1', input))).toBe('already-sent');
    expect(await reason(h.service.send('copy2', 'call_2', input))).toBe('already-sent');
    expect(h.google.delivered).toBe(2);
    await h.remove('copy2');
    expect(readdirSync(join(h.root, 'drafts'))).toEqual([]);
    await h.service.close();
  });

  it('a fork whose line an earlier version broke still refuses a draft that has a record anywhere', async () => {
    const h = await line();
    await h.service.send('orig', 'call_1', input);
    h.google.send = 'lost';
    expect(await reason(h.service.send('orig', 'call_u', input))).toBe('delivery-unknown');
    h.google.send = 'ok';
    // The earlier version deleted `copy` and kept no name of its original.
    const parents = new Map<string, string | null>([
      ['orig', null],
      ['copy2', 'copy'],
    ]);
    h.service.attach({ servedChanged: () => {}, stateChanged: () => {}, forks: () => ({ parents, forking: [] }) });
    expect(await states(h, 'copy2')).toEqual({});
    expect(await reason(h.service.send('copy2', 'call_1', input))).toBe('already-sent');
    expect((await h.service.send('copy2', 'call_2', input)).draft.state).toBe('sent');

    // "Not sent" opens it from the broken side too, and then one Send goes.
    expect(await reason(h.service.markNotSent('copy2', 'call_1'))).toBe('already-sent');
    expect(await reason(h.service.send('copy2', 'call_u', input))).toBe('delivery-unknown');
    expect(await reason(h.service.discard('copy2', 'call_u'))).toBe('delivery-unknown');
    const delivered = h.google.delivered;
    await h.service.markNotSent('copy2', 'call_u');
    expect(await states(h, 'orig')).toEqual({ call_1: 'sent' });
    expect((await h.service.send('copy2', 'call_u', input)).draft.state).toBe('sent');
    expect(await reason(h.service.send('orig', 'call_u', input))).toBe('already-sent');
    expect(h.google.delivered).toBe(delivered + 1);
    await h.service.close();
  });

  it('a records file that does not read sends nothing from any conversation of the line', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-gmail-svc-'));
    mkdirSync(join(root, 'drafts'));
    writeFileSync(join(root, 'drafts', 'orig.json'), 'not json');
    const h = await line(root);
    for (const id of ['orig', 'copy', 'copy2']) {
      expect(await reason(h.service.draftsOf(id))).toBe('drafts-unreadable');
      expect(await reason(h.service.send(id, 'call_1', input))).toBe('drafts-unreadable');
    }
    expect(h.google.sends()).toBe(0);
    expect((await h.service.send('other', 'call_9', input)).draft.state).toBe('sent');
    expect(readFileSync(join(root, 'drafts', 'orig.json'), 'utf8')).toBe('not json');
    await h.service.close();
  });
});

describe('Disconnect that cannot finish', () => {
  it('turns Gmail off and saves that first; a failed revoke stays pending and is tried again at start', async () => {
    const h = harness();
    await connected(h);
    h.google.revoke = 'down';
    const state = await h.service.disconnect(DANA);
    expect(state).toMatchObject({ status: 'not-connected', accounts: [], cleanupPending: true });
    expect(h.service.serves('chat')).toBe(false);
    expect(h.service.issueKey('chat')).toBeNull();
    expect(JSON.parse(readFileSync(join(h.root, 'gmail.json'), 'utf8'))).toMatchObject({
      accounts: [{ email: DANA, cleanup: true, useInChat: false, useInWork: false }],
    });
    // The grant is still live, so its refresh token stays where only the store holds it, unused.
    expect(await h.secrets.get(DANA_ITEM)).toBe('1//refresh-1');
    expect(await reason(h.service.connect('connect'))).toBe('cleanup-pending');
    await h.service.close();

    const again = harness({ secrets: h.secrets }, h.root);
    expect((await again.service.read()).status).toBe('not-connected');
    await until(() => !again.service.state().cleanupPending);
    expect(again.google.calls.find((c) => c.path === '/revoke')?.form?.get('token')).toBe('1//refresh-1');
    expect(await again.secrets.get(DANA_ITEM)).toBeNull();
    expect(JSON.parse(readFileSync(join(h.root, 'gmail.json'), 'utf8')).accounts).toEqual([]);
    await again.service.close();
  });

  it('a secret store that does not answer stays pending, and the next Disconnect finishes it', async () => {
    const h = harness();
    await connected(h);
    const store = h.secrets as MemoryGmailSecretStore;
    store.down = true;
    expect(await h.service.disconnect(DANA)).toMatchObject({ status: 'not-connected', cleanupPending: true });
    store.down = false;
    expect(await h.service.disconnect(DANA)).toMatchObject({ status: 'not-connected', cleanupPending: false });
    expect(store.items.size).toBe(0);
    await h.service.close();
  });
});
