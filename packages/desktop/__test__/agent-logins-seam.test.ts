/**
 * The agent's sign-in, end to end in one process: the `mlx_logins` server's real `LoginsTools` asks over a real Unix
 * socket, the real `LoginBroker` checks the session's key, and the real `AgentLogins` reads the real Password book and
 * asks MAIN through the real `PeekService`, broker, coordinator, helper (fake SDK) and frame preload of the Peek seam.
 * Only the card is a function here: it records what the person would read and answers Fill once. The frame gets the
 * value; the text the model reads, the card and every log hold none.
 */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { AgentLogins, type LoginAsk, LoginsTools, readLoginsConfig } from '@mlx-node/dashboard';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { PEEK_LOG } from '../src/main/peek-signin.js';
import type { FieldInfo } from '../src/preload/frame.cjs';
import { cleanSeams, GITHUB_FIELDS, PASSWORD, seam, until } from './peek-seam-fixture.js';

const CODE = 'S3CRET-482913';
const CODE_FIELDS: FieldInfo[] = [
  { ...GITHUB_FIELDS[0]!, type: 'text', autocomplete: 'one-time-code', name: 'app_otp', id: 'app_totp' },
];

const roots: string[] = [];
const closers: Array<() => Promise<void>> = [];

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
});

afterEach(async () => {
  vi.useRealTimers();
  for (const close of closers.splice(0)) await close();
  for (const dir of roots.splice(0)) rmSync(dir, { recursive: true, force: true });
  cleanSeams();
});

async function agentSeam(itemId: string) {
  const s = seam();
  await s.book.add({ account: 'Personal', picks: [{ vaultId: 'v1', itemId }] });
  await s.book.settings({ agents: true });
  const login = (await s.book.state()).logins[0];
  if (login === undefined) throw new Error('the book did not add the login');
  const asks: LoginAsk[] = [];
  const root = mkdtempSync(join(tmpdir(), 'mlxal-'));
  roots.push(root);
  let turn = new AbortController();
  const logins = new AgentLogins({
    book: s.book,
    brokerDir: join(root, 'l'),
    peek: s.peek,
    ask: (_session, ask) => {
      asks.push(structuredClone(ask));
      return Promise.resolve('fill');
    },
    peerLed: () => false,
    // The turn the calls run for, live until `endTurn`.
    stops: () => turn.signal,
  });
  closers.push(() => logins.close());
  await logins.fresh();
  const key = logins.issueKey('chat');
  if (key === null) throw new Error('no key');
  logins.bindKey(key, 'sess-a');
  const tools = new LoginsTools(readLoginsConfig({ MLX_LOGINS_ENDPOINT: logins.endpoint, MLX_LOGINS_KEY: key }));
  s.frameDocument.show();
  await until(() => s.signin.snapshot(7)?.forms.length === 1);
  const endTurn = (): void => {
    turn.abort();
    turn = new AbortController();
  };
  return { s, login, asks, tools, logins, key, endTurn };
}

function leaks(s: ReturnType<typeof seam>, ...more: unknown[]): string[] {
  return [s.toPanel, s.snapshots, s.logs, s.hostLogs, s.events, ...more].map((one) =>
    typeof one === 'string' ? one : JSON.stringify(one),
  );
}

describe('fill_login across the seam', () => {
  it('fills the Peek page after Fill once and tells the model only what was filled', async () => {
    const { s, login, asks, tools } = await agentSeam('github');
    const text = await tools.call('fill_login', { id: login.id, reason: 'Open the repository settings' });
    expect(text).toBe('{"ok":true,"filled":["username","password"],"site":"github.com","title":"GitHub"}');
    expect(asks).toEqual([
      {
        site: 'github.com',
        tab: 'Sign in to GitHub',
        quote: 'Open the repository settings',
        crossSite: null,
        title: 'GitHub',
        username: 'octo',
        vault: 'Personal',
        methods: ['password'],
      },
    ]);
    expect(s.frameDocument.inputs.map((input) => input.log.filter((line) => line.startsWith('value=')))).toEqual([
      ['value=octo'],
      [`value=${PASSWORD}`],
    ]);
    for (const shown of leaks(s, text, asks)) expect(shown).not.toContain(PASSWORD);
    expect(s.signin.heldValues()).toBe(0);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('fills the code on the next page with no second card while the grant lives', async () => {
    const { s, login, asks, tools } = await agentSeam('github-work');
    expect(JSON.parse(await tools.call('fill_login', { id: login.id, reason: null }))).toMatchObject({ ok: true });
    const codePage = s.navigate('https://github.com/sessions/two-factor/app', CODE_FIELDS);
    codePage.show();
    await until(() => s.signin.snapshot(7)?.forms[0]?.kind === 'code');
    const text = await tools.call('fill_login', { id: login.id, reason: null });
    expect(text).toBe('{"ok":true,"filled":["one-time code"],"site":"github.com","title":"GitHub work"}');
    expect(asks).toHaveLength(1);
    expect(codePage.inputs[0]!.log.filter((line) => line.startsWith('value='))).toEqual([`value=${CODE}`]);
    for (const shown of leaks(s, text, asks)) {
      expect(shown).not.toContain(PASSWORD);
      expect(shown).not.toContain(CODE);
    }
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  // Mutation: AgentLogins keeps MAIN's grant past the turn's end → the next turn fills the code with no card.
  it("the end of the turn that got Fill once drops MAIN's grant: the next turn's code needs a card", async () => {
    const { s, login, asks, tools, endTurn } = await agentSeam('github-work');
    expect(JSON.parse(await tools.call('fill_login', { id: login.id, reason: null }))).toMatchObject({ ok: true });
    endTurn();
    const codePage = s.navigate('https://github.com/sessions/two-factor/app', CODE_FIELDS);
    codePage.show();
    await until(() => s.signin.snapshot(7)?.forms[0]?.kind === 'code');
    const text = await tools.call('fill_login', { id: login.id, reason: null });
    expect(text).toBe('{"ok":false,"reason":"timed_out"}');
    expect(asks).toHaveLength(1);
    expect(codePage.inputs[0]!.log.filter((line) => line.startsWith('value='))).toEqual([]);
    expect(s.signin.heldValues()).toBe(0);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('answers password_in_address for a form that would submit with GET, and writes nothing into it', async () => {
    const { s, login, asks, tools } = await agentSeam('github');
    s.frameDocument.form.setAttribute('method', 'get');
    const text = await tools.call('fill_login', { id: login.id, reason: null });
    expect(text).toBe('{"ok":false,"reason":"password_in_address"}');
    expect(asks).toHaveLength(1);
    expect(s.frameDocument.inputs.flatMap((input) => input.log.filter((line) => line.startsWith('value=')))).toEqual(
      [],
    );
    for (const shown of leaks(s, text, asks)) expect(shown).not.toContain(PASSWORD);
    expect(s.signin.heldValues()).toBe(0);
    s.guest.emit('destroyed');
    s.host.dispose();
  });

  it('answers not_https for a sign-in page on plain http, with no card and no fill', async () => {
    const { s, login, asks, tools } = await agentSeam('github');
    const http = s.navigate('http://github.com/login', GITHUB_FIELDS);
    http.show();
    expect(await tools.call('fill_login', { id: login.id, reason: null })).toBe('{"ok":false,"reason":"not_https"}');
    expect(asks).toEqual([]);
    expect(http.inputs.flatMap((input) => input.log.filter((line) => line.startsWith('value=')))).toEqual([]);
    s.guest.emit('destroyed');
    s.host.dispose();
  });
});

describe('a fill whose call goes before 1Password answers', () => {
  const values = (s: ReturnType<typeof seam>): string[] =>
    s.frameDocument.inputs.flatMap((input) => input.log.filter((line) => line.startsWith('value=')));

  /** Fill once was pressed and MAIN asked 1Password, which has not answered yet. */
  async function heldFill() {
    const seamed = await agentSeam('github');
    const release = seamed.s.holdHelper();
    const abort = new AbortController();
    const text = seamed.tools.call('fill_login', { id: seamed.login.id, reason: null }, abort.signal);
    await until(() => seamed.s.signin.snapshot(7)?.flow?.phase === 'waiting');
    return { ...seamed, release, abort, text };
  }

  /** MAIN ended the fill as cancelled; 1Password's answer then comes and reaches no page. */
  async function endsCancelled(held: Awaited<ReturnType<typeof heldFill>>): Promise<void> {
    await until(() => held.s.signin.snapshot(7)?.flow === null);
    held.release();
    await until(() => held.s.logs.includes(PEEK_LOG.lateAnswer));
    expect(values(held.s)).toEqual([]);
    expect(held.s.toFrame).toEqual([]);
    expect(held.s.signin.heldValues()).toBe(0);
    expect((await held.s.peek.targets())[0]?.grant).toBeNull();
    held.s.guest.emit('destroyed');
    held.s.host.dispose();
  }

  it('fills nothing when the agent cancels the call (a Stop)', async () => {
    const held = await heldFill();
    held.abort.abort();
    expect(await held.text).toBe('{"ok":false,"reason":"unavailable"}');
    await endsCancelled(held);
  });

  it("fills nothing when the session's key is revoked (the session ended or the conversation was deleted)", async () => {
    const held = await heldFill();
    held.logins.revokeKey(held.key);
    await endsCancelled(held);
    expect(await held.text).toBe('{"ok":false,"reason":"unavailable"}');
  });

  it('fills nothing when "Agents can ask to sign in" goes off, and tells the agent so', async () => {
    const held = await heldFill();
    await held.s.book.settings({ agents: false });
    await endsCancelled(held);
    expect(await held.text).toBe('{"ok":false,"reason":"agents_off"}');
  });
});
