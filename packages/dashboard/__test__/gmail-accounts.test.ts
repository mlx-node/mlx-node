/**
 * Several Gmail accounts against a fake Google that tells the accounts apart by their tokens: Add, the same account
 * again, the limit of five, Disconnect and end of access per account, the routing of `mlx_gmail` calls over the real
 * socket (search merge, read and draft account rules, accounts off, ended or gone never reached), Send from the
 * draft's account, and the reset of a single-account settings file.
 */

import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { ApiError } from '../src/api/errors.js';
import { SCOPE_READ, SCOPE_SEND } from '../src/chat/gmail-account/oauth.js';
import { GMAIL_LEGACY_ACCOUNT, MemoryGmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import { GmailService } from '../src/chat/gmail-account/service.js';
import { GMAIL_ACCOUNTS_MAX } from '../src/chat/gmail-account/types.js';
import { askBroker } from '../src/chat/gmail/broker-client.js';
import type { BrokerRequest } from '../src/chat/gmail/broker-wire.js';
import { formatDraftText, formatErrorText, parseGmailResultText } from '../src/chat/gmail/result-text.js';
import type { ChatMode } from '../src/chat/types.js';

const OAUTH = 'http://127.0.0.1:9';
const GMAIL = 'http://127.0.0.1:8';
const CLIENT = { id: 'client-id.apps.googleusercontent.com', secret: 'GOCSPX-client-secret' };
const DANA = 'dana@example.com';
const WORK = 'work@example.com';
const BOTH = `${SCOPE_READ} ${SCOPE_SEND}`;

interface Mail {
  id: string;
  threadId: string;
  /** Epoch ms, as `internalDate`. */
  at: number;
}

/** Google for several accounts: every token it gives is bound to the account that signed in. */
class FakeGoogle {
  /** The account the next consent comes back as, and the scopes it grants. */
  next = { email: DANA, scope: BOTH };
  readonly owner = new Map<string, string>();
  readonly scopes = new Map<string, string>();
  readonly mail = new Map<string, Mail[]>();
  readonly ended = new Set<string>();
  readonly revoked: string[] = [];
  /** While true, `/revoke` fails as with no network. */
  revokeDown = false;
  readonly sends: Array<{ email: string; raw: string; threadId: unknown }> = [];
  /** Every Gmail API call: the account of its token and its path. */
  readonly gmailCalls: Array<{ email: string | undefined; path: string; max: string | null }> = [];
  private issued = 0;

  readonly fetch: typeof fetch = async (input, init) => {
    const url = new URL(input instanceof URL ? input.href : typeof input === 'string' ? input : input.url);
    const headers = new Headers(init?.headers);
    const body = typeof init?.body === 'string' ? init.body : '';
    const bearer = (headers.get('authorization') ?? '').slice('Bearer '.length);
    if (url.origin === OAUTH) return this.oauth(url.pathname, new URLSearchParams(body));
    const email = this.owner.get(bearer);
    this.gmailCalls.push({ email, path: url.pathname, max: url.searchParams.get('maxResults') });
    if (email === undefined || this.ended.has(email)) return reply(401, {});
    return this.gmail(url, email, body);
  };

  private oauth(path: string, form: URLSearchParams): Response {
    if (path === '/revoke') {
      if (this.revokeDown) throw new TypeError('fetch failed');
      this.revoked.push(form.get('token') ?? '');
      return reply(200, {});
    }
    const grant = form.get('grant_type');
    let email = this.next.email;
    let scope = this.next.scope;
    if (grant === 'refresh_token') {
      const known = this.owner.get(form.get('refresh_token') ?? '');
      if (known === undefined || this.ended.has(known)) return reply(400, { error: 'invalid_grant' });
      email = known;
      scope = this.scopes.get(form.get('refresh_token') ?? '') ?? BOTH;
    }
    this.issued += 1;
    const access = `ya29.${email}-${this.issued}`;
    this.owner.set(access, email);
    this.scopes.set(access, scope);
    const out: Record<string, unknown> = { access_token: access, expires_in: 3599, scope, token_type: 'Bearer' };
    if (grant === 'authorization_code') {
      const refresh = `1//${email}-${this.issued}`;
      this.owner.set(refresh, email);
      this.scopes.set(refresh, scope);
      out.refresh_token = refresh;
    }
    return reply(200, out);
  }

  private gmail(url: URL, email: string, body: string): Response {
    const path = url.pathname;
    const mine = this.mail.get(email) ?? [];
    if (path === '/gmail/v1/users/me/profile') return reply(200, { emailAddress: email.toUpperCase() });
    if (path === '/gmail/v1/users/me/messages') {
      const max = Number(url.searchParams.get('maxResults'));
      return reply(200, { messages: mine.slice(0, max).map((m) => ({ id: m.id, threadId: m.threadId })) });
    }
    if (path === '/gmail/v1/users/me/messages/send') {
      const json = JSON.parse(body) as { raw: string; threadId?: string };
      this.sends.push({ email, raw: Buffer.from(json.raw, 'base64url').toString('utf8'), threadId: json.threadId });
      return reply(200, { id: `sent${this.sends.length}`, threadId: json.threadId ?? 'newthread' });
    }
    const messageId = after(path, '/gmail/v1/users/me/messages/');
    const message = mine.find((m) => m.id === messageId);
    if (message !== undefined) {
      return reply(200, {
        id: message.id,
        threadId: message.threadId,
        internalDate: String(message.at),
        snippet: `${email} ${message.id}`,
        payload: { headers: [{ name: 'Subject', value: `Hi ${message.id}` }] },
      });
    }
    const threadId = after(path, '/gmail/v1/users/me/threads/');
    const thread = mine.filter((m) => m.threadId === threadId);
    if (thread.length > 0) {
      return reply(200, {
        id: threadId,
        messages: thread.map((m) => ({
          id: m.id,
          internalDate: String(m.at),
          payload: {
            mimeType: 'text/plain',
            headers: [
              { name: 'Subject', value: `Hi ${m.id}` },
              { name: 'Message-ID', value: `<${m.id}@mail.example.com>` },
            ],
            body: { data: Buffer.from(`Text of ${m.id}`).toString('base64url') },
          },
        })),
      });
    }
    return reply(404, {});
  }
}

function after(path: string, prefix: string): string | null {
  return path.startsWith(prefix) ? path.slice(prefix.length) : null;
}

function reply(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

interface Harness {
  service: GmailService;
  google: FakeGoogle;
  secrets: MemoryGmailSecretStore;
  root: string;
  served: number;
}

function harness(
  root = mkdtempSync(join(tmpdir(), 'mlx-gmail-acc-')),
  secrets = new MemoryGmailSecretStore(),
): Harness {
  const google = new FakeGoogle();
  const h: Harness = { service: undefined as unknown as GmailService, google, secrets, root, served: 0 };
  h.service = new GmailService({
    paths: { settings: join(root, 'gmail.json'), brokerDir: join(root, 'gmail'), drafts: join(root, 'drafts') },
    client: CLIENT,
    secrets,
    fetch: google.fetch,
    oauthBase: OAUTH,
    gmailBase: GMAIL,
    keychainCallMs: 200,
  });
  h.service.attach({ servedChanged: () => (h.served += 1), stateChanged: () => {} });
  return h;
}

async function browserBack(authUrl: string, query: Record<string, string>): Promise<string> {
  const url = new URL(authUrl);
  const back = new URL(url.searchParams.get('redirect_uri')!);
  back.searchParams.set('state', url.searchParams.get('state')!);
  for (const [k, v] of Object.entries(query)) back.searchParams.set(k, v);
  return (await fetch(back)).text();
}

/** An Add (or a sign-in again of `again`) that comes back as `email` with `scope`. */
async function signIn(h: Harness, email: string, scope = BOTH, again: string | null = null): Promise<string> {
  h.google.next = { email, scope };
  const started = await h.service.connect('connect', again);
  return browserBack(started.authUrl, { code: `4/${email}` });
}

async function reason(promise: Promise<unknown>): Promise<string | undefined> {
  const error = await promise.then(
    () => null,
    (e: unknown) => e,
  );
  expect(error).toBeInstanceOf(ApiError);
  return (error as ApiError).reason;
}

/** Dana and Work connected and on for Chat and Work, with mail in each. */
async function twoAccounts(): Promise<Harness> {
  const h = harness();
  h.google.mail.set(DANA, [
    { id: 'd1', threadId: 'td1', at: Date.UTC(2026, 11, 3, 9) },
    { id: 'd2', threadId: 'td2', at: Date.UTC(2026, 11, 1, 9) },
  ]);
  h.google.mail.set(WORK, [
    { id: 'w1', threadId: 'tw1', at: Date.UTC(2026, 11, 2, 9) },
    { id: 'w2', threadId: 'tw2', at: Date.UTC(2026, 10, 30, 9) },
  ]);
  await signIn(h, DANA);
  await signIn(h, WORK);
  await h.service.fresh();
  return h;
}

function ask(h: Harness, key: string, request: BrokerRequest): Promise<string> {
  return askBroker({ endpoint: h.service.endpoint, key }, request);
}

function search(account: string | null = null, max = 10): BrokerRequest {
  return { tool: 'gmail_search', query: 'in:inbox', max, account };
}

function read(threadId: string, account: string | null = null): BrokerRequest {
  return { tool: 'gmail_read', threadId, account };
}

function draft(threadId: string | null, from: string | null = null): BrokerRequest {
  return { tool: 'gmail_draft', threadId, from };
}

function key(h: Harness, mode: ChatMode = 'chat'): string {
  const k = h.service.issueKey(mode);
  expect(k).not.toBeNull();
  return k!;
}

describe('adding accounts', () => {
  it('adds a second account by its profile address, in add order, each with its own Keychain item', async () => {
    const h = harness();
    expect(await signIn(h, DANA)).toContain('Gmail is connected to Portato');
    const served = h.served;
    const add = await h.service.connect('connect');
    expect(new URL(add.authUrl).searchParams.get('prompt')).toBe('consent select_account');
    expect(add.gmail).toMatchObject({ status: 'connected', signIn: { purpose: 'connect', account: null } });
    h.google.next = { email: WORK, scope: SCOPE_READ };
    await browserBack(add.authUrl, { code: '4/work' });
    const state = await h.service.read();
    expect(state.accounts.map((a) => [a.email, a.status, a.canSend, a.useInChat, a.useInWork])).toEqual([
      [DANA, 'connected', true, true, true],
      [WORK, 'connected', false, true, true],
    ]);
    expect(state.lastSignIn).toMatchObject({ purpose: 'connect', outcome: 'connected', account: WORK });
    // The profile gives the address in capitals: the account id is lowercased.
    expect([...h.secrets.items.keys()]).toEqual([`gmail:${DANA}`, `gmail:${WORK}`]);
    expect(h.service.accounts('chat')).toEqual([DANA, WORK]);
    // The list each mode reaches changed: sessions are told, though Gmail was on already.
    expect(h.served).toBeGreaterThan(served);
    const file = JSON.parse(readFileSync(join(h.root, 'gmail.json'), 'utf8')) as Record<string, unknown>;
    expect(Object.keys(file)).toEqual(['version', 'askBeforeWeb', 'accounts']);
    expect(file).toMatchObject({
      version: 2,
      askBeforeWeb: true,
      accounts: [
        { email: DANA, ended: false, cleanup: false },
        { email: WORK, scopes: [SCOPE_READ], ended: false, cleanup: false, useInChat: true, useInWork: true },
      ],
    });
    expect(readFileSync(join(h.root, 'gmail.json'), 'utf8')).not.toContain('ya29');
    await h.service.close();
  });

  it('an Add of an account it holds replaces its tokens and scopes, keeps its switches, and adds no copy', async () => {
    const h = harness();
    await signIn(h, DANA, SCOPE_READ);
    await h.service.setSwitches({ account: DANA, useInWork: false });
    const firstToken = h.secrets.items.get(`gmail:${DANA}`);
    await signIn(h, DANA, BOTH);
    const state = await h.service.read();
    expect(state.accounts).toHaveLength(1);
    expect(state.accounts[0]).toMatchObject({ email: DANA, canSend: true, useInChat: true, useInWork: false });
    expect(h.secrets.items.get(`gmail:${DANA}`)).not.toBe(firstToken);
    // The old grant is the same account's: revoking it would end the new one too.
    expect(h.google.revoked).toEqual([]);
    expect(h.service.secretNeedles()).toContain(firstToken);
    await h.service.close();
  });

  it('refuses a sixth account before the browser opens; a held account can still sign in again', async () => {
    const h = harness();
    for (let i = 0; i < GMAIL_ACCOUNTS_MAX; i++) await signIn(h, `a${i}@example.com`);
    expect((await h.service.read()).accounts).toHaveLength(GMAIL_ACCOUNTS_MAX);
    const error = await h.service.connect('connect').then(
      () => null,
      (e: unknown) => e as ApiError,
    );
    expect([error?.code, error?.reason]).toEqual(['E_CONFLICT', 'accounts-full']);
    expect(h.service.state().signIn).toBeNull();
    expect(await signIn(h, 'a2@example.com', BOTH, 'a2@example.com')).toContain('Gmail is connected');
    expect((await h.service.read()).accounts).toHaveLength(GMAIL_ACCOUNTS_MAX);
    await h.service.close();
  });

  it('Allow sending of one account never revokes the grant of another account it holds', async () => {
    const h = harness();
    await signIn(h, DANA, SCOPE_READ);
    await signIn(h, WORK);
    h.google.next = { email: WORK, scope: BOTH };
    const allow = await h.service.connect('allow-send', DANA);
    expect(new URL(allow.authUrl).searchParams.get('login_hint')).toBe(DANA);
    await browserBack(allow.authUrl, { code: '4/work-again' });
    expect(h.service.state().lastSignIn).toMatchObject({
      purpose: 'allow-send',
      outcome: 'wrong-account',
      account: DANA,
    });
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(h.google.revoked).toEqual([]);
    expect(h.service.state().accounts.map((a) => [a.email, a.canSend])).toEqual([
      [DANA, false],
      [WORK, true],
    ]);
    await h.service.close();
  });
});

describe('one account at a time', () => {
  it('Disconnect ends only that account; the last one turns Ask before web search on again', async () => {
    const h = await twoAccounts();
    await h.service.setSwitches({ askBeforeWeb: false });
    const workToken = h.secrets.items.get(`gmail:${WORK}`)!;
    const chat = key(h);
    const state = await h.service.disconnect(WORK);
    expect(state.accounts.map((a) => a.email)).toEqual([DANA]);
    expect(state).toMatchObject({ askBeforeWeb: false, cleanupPending: false });
    expect(h.google.revoked).toEqual([workToken]);
    expect(h.secrets.items.has(`gmail:${WORK}`)).toBe(false);
    expect(h.service.accounts('chat')).toEqual([DANA]);
    // The key stays live for Dana, and Work is out of its reach even when named.
    expect(await ask(h, chat, search(WORK))).toBe(formatErrorText('unknown-account', [DANA]));
    expect(parseGmailResultText(await ask(h, chat, search()))).toMatchObject({ kind: 'search', accounts: [] });
    expect(h.google.gmailCalls.filter((c) => c.email === WORK && c.path.endsWith('/messages'))).toHaveLength(0);
    expect(await reason(h.service.disconnect(WORK))).toBe('not-connected');

    const last = await h.service.disconnect(DANA);
    expect(last).toMatchObject({ status: 'not-connected', accounts: [], askBeforeWeb: true });
    expect(h.secrets.items.size).toBe(0);
    expect(await ask(h, chat, search())).toBe(formatErrorText('needs-token'));
    await h.service.close();
  });

  it('switches of one account leave the other as it is; without an account they set every account', async () => {
    const h = await twoAccounts();
    await h.service.setSwitches({ account: WORK, useInChat: false });
    expect(h.service.accounts('chat')).toEqual([DANA]);
    expect(h.service.accounts('work')).toEqual([DANA, WORK]);
    const work = key(h, 'work');
    const chat = key(h, 'chat');
    expect(await ask(h, chat, read('tw1', WORK))).toBe(formatErrorText('unknown-account', [DANA]));
    expect(parseGmailResultText(await ask(h, work, read('tw1', WORK)))).toMatchObject({
      kind: 'thread',
      account: WORK,
    });
    await h.service.setSwitches({ useInChat: false, useInWork: false });
    expect(h.service.accounts('chat')).toEqual([]);
    expect(h.service.accounts('work')).toEqual([]);
    expect(h.service.issueKey('work')).toBeNull();
    expect(await ask(h, work, read('tw1', WORK))).toBe(formatErrorText('needs-token'));
    await h.service.close();
  });

  it('the end of access of one account leaves the other on; signing it in again turns it back on', async () => {
    const h = await twoAccounts();
    const chat = key(h);
    // Google ends Work's grant; its next refresh hears `invalid_grant`.
    h.google.ended.add(WORK);
    await expireAndRefresh(h);
    expect(h.service.state().accounts.map((a) => [a.email, a.status, a.useInChat])).toEqual([
      [DANA, 'connected', true],
      [WORK, 'access-ended', false],
    ]);
    expect(h.secrets.items.has(`gmail:${WORK}`)).toBe(false);
    expect(h.service.accounts('chat')).toEqual([DANA]);
    expect(await ask(h, chat, read('tw1', WORK))).toBe(formatErrorText('unknown-account', [DANA]));
    expect(await ask(h, chat, read('td1'))).toContain('GMAIL_THREAD thread=td1');

    h.google.ended.delete(WORK);
    await signIn(h, WORK, BOTH, WORK);
    expect(h.service.state().accounts.map((a) => [a.email, a.status, a.useInChat])).toEqual([
      [DANA, 'connected', true],
      [WORK, 'connected', true],
    ]);
    expect(h.service.accounts('chat')).toEqual([DANA, WORK]);
    await h.service.close();
  });
});

/** Makes the next read of each account refresh its token, as one an hour old would. */
async function expireAndRefresh(h: Harness): Promise<void> {
  const service = h.service as unknown as { live: Map<string, { access: { expiresAt: number } | null }> };
  for (const live of service.live.values()) if (live.access !== null) live.access.expiresAt = 0;
  await h.service.fresh();
}

describe('Finish disconnecting (no account named)', () => {
  it('finishes a pending Disconnect and leaves the connected account, its tokens and an open sign-in alone', async () => {
    const h = await twoAccounts();
    const workToken = h.secrets.items.get(`gmail:${WORK}`)!;
    const danaToken = h.secrets.items.get(`gmail:${DANA}`)!;
    h.google.revokeDown = true;
    expect(await h.service.disconnect(WORK)).toMatchObject({ cleanupPending: true });
    expect(h.secrets.items.get(`gmail:${WORK}`)).toBe(workToken);
    const chat = key(h);
    // A sign-in again of Dana is open (an Add waits for the pending Disconnect).
    const add = await h.service.connect('connect', DANA);
    h.google.revokeDown = false;

    const state = await h.service.disconnect(null);
    expect(state).toMatchObject({ status: 'connected', cleanupPending: false, signIn: { authUrl: add.authUrl } });
    expect(state.accounts.map((a) => [a.email, a.status, a.useInChat])).toEqual([[DANA, 'connected', true]]);
    expect(h.google.revoked).toEqual([workToken]);
    expect(h.secrets.items.has(`gmail:${WORK}`)).toBe(false);
    expect(h.secrets.items.get(`gmail:${DANA}`)).toBe(danaToken);
    expect(h.service.accounts('chat')).toEqual([DANA]);
    expect(h.service.secretNeedles()).toContain(chat);
    expect(
      JSON.parse(readFileSync(join(h.root, 'gmail.json'), 'utf8')).accounts.map((a: { email: string }) => a.email),
    ).toEqual([DANA]);
    await h.service.cancel();
    await h.service.close();
  });

  it('with nothing pending changes nothing and asks Google nothing', async () => {
    const h = await twoAccounts();
    const file = readFileSync(join(h.root, 'gmail.json'), 'utf8');
    const before = h.service.state();
    const served = h.served;
    const state = await h.service.disconnect(null);
    expect(state).toEqual(before);
    expect(h.google.revoked).toEqual([]);
    expect(h.secrets.items.size).toBe(2);
    expect(readFileSync(join(h.root, 'gmail.json'), 'utf8')).toBe(file);
    expect(h.served).toBe(served);

    const empty = harness();
    expect(await empty.service.disconnect(null)).toMatchObject({ status: 'not-connected', accounts: [] });
    expect(empty.google.revoked).toEqual([]);
    await h.service.close();
    await empty.service.close();
  });
});

describe('the calls of mlx_gmail with several accounts on', () => {
  it('a search covers every account on, tags each email with its account, newest first, within max', async () => {
    const h = await twoAccounts();
    const chat = key(h);
    const result = parseGmailResultText(await ask(h, chat, search(null, 3)));
    expect(result).toMatchObject({ kind: 'search', accounts: [DANA, WORK], unsearched: [] });
    if (result?.kind !== 'search') throw new Error('not a search');
    expect(result.results.map((r) => [r.account, r.id])).toEqual([
      [DANA, 'd1'],
      [WORK, 'w1'],
      [DANA, 'd2'],
    ]);
    // Each account is asked for its share of max, not for max each.
    const lists = h.google.gmailCalls.filter((c) => c.path === '/gmail/v1/users/me/messages');
    expect(lists.map((c) => [c.email, c.max])).toEqual(
      expect.arrayContaining([
        [DANA, '2'],
        [WORK, '2'],
      ]),
    );
    expect(lists).toHaveLength(2);
    const only = parseGmailResultText(await ask(h, chat, search(WORK)));
    expect(only?.kind === 'search' && only.results.map((r) => r.account)).toEqual([WORK, WORK]);
    await h.service.close();
  });

  it('a merged search orders by the full time, not the minute shown', async () => {
    const h = await twoAccounts();
    const minute = Date.UTC(2026, 11, 4, 12, 0);
    h.google.mail.set(DANA, [{ id: 'd1', threadId: 'td1', at: minute + 1_000 }]);
    h.google.mail.set(WORK, [{ id: 'w1', threadId: 'tw1', at: minute + 59_000 }]);
    const result = parseGmailResultText(await ask(h, key(h), search(null, 1)));
    if (result?.kind !== 'search') throw new Error('not a search');
    // Both show the same minute; the later one, from the second account, wins.
    expect(result.results.map((r) => [r.account, r.id])).toEqual([[WORK, 'w1']]);
    await h.service.close();
  });

  it('a read needs the account with several on, and reaches only that account', async () => {
    const h = await twoAccounts();
    const chat = key(h);
    expect(await ask(h, chat, read('tw1'))).toBe(formatErrorText('needs-account', [DANA, WORK]));
    expect(await ask(h, chat, read('tw1', 'eve@example.com'))).toBe(formatErrorText('unknown-account', [DANA, WORK]));
    const thread = parseGmailResultText(await ask(h, chat, read('tw1', WORK)));
    expect(thread).toMatchObject({ kind: 'thread', threadId: 'tw1', account: WORK });
    // The thread is Work's: asking Dana's mailbox for it finds nothing.
    expect(parseGmailResultText(await ask(h, chat, read('tw1', DANA)))).toMatchObject({ code: 'not-found' });
    await h.service.close();
  });

  it("a draft goes out from its thread's account; a new one from `from`, or the user picks", async () => {
    const h = await twoAccounts();
    const chat = key(h);
    const before = h.google.gmailCalls.length;
    // Unknown thread, no `from`: the model has to say.
    expect(await ask(h, chat, draft('tw1'))).toBe(formatErrorText('needs-account', [DANA, WORK]));
    await ask(h, chat, search());
    const calls = h.google.gmailCalls.length;
    expect(await ask(h, chat, draft('tw1'))).toBe(formatDraftText(WORK));
    expect(await ask(h, chat, draft('tw1', WORK))).toBe(formatDraftText(WORK));
    expect(await ask(h, chat, draft('tw1', DANA))).toBe(formatErrorText('other-account', [WORK]));
    expect(await ask(h, chat, draft(null))).toBe(formatDraftText(null));
    expect(await ask(h, chat, draft(null, DANA))).toBe(formatDraftText(DANA));
    expect(await ask(h, chat, draft(null, 'eve@example.com'))).toBe(formatErrorText('unknown-account', [DANA, WORK]));
    // A draft asks Google nothing.
    expect(h.google.gmailCalls.length).toBe(calls);
    expect(calls).toBeGreaterThan(before);
    // Another session knows nothing of this one's threads.
    expect(await ask(h, key(h), draft('tw1'))).toBe(formatErrorText('needs-account', [DANA, WORK]));
    // The thread's account turned off for Chat: the draft cannot go out from it.
    await h.service.setSwitches({ account: WORK, useInChat: false });
    expect(await ask(h, chat, draft('tw1'))).toBe(formatErrorText('unknown-account', [DANA]));
    expect(await ask(h, chat, draft(null))).toBe(formatDraftText(DANA));
    await h.service.close();
  });

  it('with one account on, nothing is tagged and its account is the default', async () => {
    const h = await twoAccounts();
    await h.service.setSwitches({ account: DANA, useInChat: false });
    const chat = key(h);
    const result = parseGmailResultText(await ask(h, chat, search()));
    expect(result).toMatchObject({
      kind: 'search',
      accounts: [],
      results: [{ account: null, id: 'w1' }, { id: 'w2' }],
    });
    expect(parseGmailResultText(await ask(h, chat, read('tw1')))).toMatchObject({ kind: 'thread', account: null });
    expect(await ask(h, chat, draft(null))).toBe(formatDraftText(WORK));
    expect(await ask(h, chat, search(DANA))).toBe(formatErrorText('unknown-account', [WORK]));
    expect(h.google.gmailCalls.some((c) => c.email === DANA && c.path === '/gmail/v1/users/me/messages')).toBe(false);
    await h.service.close();
  });
});

describe('Send from the draft account', () => {
  it("uses that account's token and address, records the account, and refuses an account that cannot send", async () => {
    const h = harness();
    h.google.mail.set(WORK, [{ id: 'w1', threadId: 'tw1', at: 1 }]);
    await signIn(h, DANA, SCOPE_READ);
    await signIn(h, WORK);
    const sent = await h.service.send('conv', 'call_1', {
      account: WORK,
      to: 'sam@example.com',
      subject: 'Re: Hi',
      body: 'Yes.',
      threadId: 'tw1',
    });
    expect(sent.draft).toMatchObject({ state: 'sent', account: WORK, threadId: 'tw1' });
    expect(h.google.sends).toHaveLength(1);
    expect(h.google.sends[0]).toMatchObject({ email: WORK, threadId: 'tw1' });
    expect(h.google.sends[0]!.raw).toContain(`From: ${WORK}\r\n`);
    expect(h.google.sends[0]!.raw).toContain('In-Reply-To: <w1@mail.example.com>\r\n');
    expect((await h.service.draftsOf('conv')).drafts.call_1).toMatchObject({ account: WORK });

    const input = { to: 'sam@example.com', subject: 's', body: 'b' };
    expect(await reason(h.service.send('conv', 'call_2', { ...input, account: DANA }))).toBe('read-only');
    expect(await reason(h.service.send('conv', 'call_3', { ...input, account: 'eve@example.com' }))).toBe(
      'not-connected',
    );
    await h.service.disconnect(WORK);
    expect(await reason(h.service.send('conv', 'call_4', { ...input, account: WORK }))).toBe('not-connected');
    expect(h.google.sends).toHaveLength(1);
    await h.service.close();
  });
});

describe('a settings file of the single-account build', () => {
  it('ends its sign-in at Google, deletes its Keychain item, and starts empty', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-gmail-v1-'));
    writeFileSync(
      join(root, 'gmail.json'),
      `${JSON.stringify({
        version: 1,
        connected: true,
        ended: false,
        email: DANA,
        scopes: [SCOPE_READ, SCOPE_SEND],
        checkedAt: 1,
        useInChat: true,
        useInWork: true,
        askBeforeWeb: false,
        cleanup: false,
      })}\n`,
    );
    const secrets = new MemoryGmailSecretStore();
    secrets.items.set(GMAIL_LEGACY_ACCOUNT, '1//old-refresh');
    const h = harness(root, secrets);
    const state = await h.service.read();
    expect(state).toMatchObject({ status: 'not-connected', accounts: [], askBeforeWeb: true, cleanupPending: false });
    expect(h.google.revoked).toEqual(['1//old-refresh']);
    expect(secrets.items.size).toBe(0);
    expect(JSON.parse(readFileSync(join(root, 'gmail.json'), 'utf8'))).toEqual({
      version: 2,
      askBeforeWeb: true,
      accounts: [],
    });
    expect(h.service.secretNeedles()).toContain('1//old-refresh');
    await h.service.close();
  });
});
