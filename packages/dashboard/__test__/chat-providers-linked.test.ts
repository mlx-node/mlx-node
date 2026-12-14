/**
 * Web search keys linked from 1Password (`ProvidersService` with `links`): the links are read from the book at start,
 * but a value only before a session starts or loads (`resolveLinked`, the wait bounded) or on Check; a late value
 * restarts the idle hosts; the link wins over a Keychain key, which stays; the value is a redaction needle and never
 * part of a list. A fake book answers the links; a memory key store; fake timers for the waits; no network.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { chatPaths, type ChatPaths } from '../src/chat/paths.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import {
  KEY_CHECK_WAIT_MS,
  KEY_RESOLVE_RETRY_MS,
  KEY_RESOLVE_WAIT_MS,
  type ProviderLinks,
  ProvidersService,
} from '../src/chat/providers/service.js';
import type { KeyedProviderId, ProvidersResponse, ProviderState } from '../src/chat/providers/types.js';
import { PasswordBookService } from '../src/onepassword/book-service.js';
import { BookStore, emptyBook } from '../src/onepassword/book.js';
import { fakeService, until, type FakeService, type Json } from './helpers/chat-fake.js';

const LINKED = 'exa-linked-key-7f3a9c2e';
const KEYCHAIN = 'exa-keychain-key-0001';

let root: string;
let paths: ChatPaths;

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'mlx-providers-linked-'));
  paths = chatPaths(join(root, 'chat'));
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  rmSync(root, { recursive: true, force: true });
});

type Answer = { value: string } | { code: string };

/** A fake Password book: its links, and each resolve held until the test answers it. */
function fakeLinks(initial: Array<[KeyedProviderId, string]> = [['exa', 'pb_00000001']]) {
  let links = new Map<KeyedProviderId, string>(initial);
  const asked: string[] = [];
  const held: Array<{ id: string; answer: (answer: Answer) => void }> = [];
  let auto: ((id: string) => Answer) | null = null;
  const signals: AbortSignal[] = [];
  const book: ProviderLinks = {
    linked: () => Promise.resolve(new Map(links)),
    resolve: (id, signal) => {
      asked.push(id);
      if (signal !== undefined) signals.push(signal);
      if (auto !== null) return Promise.resolve(auto(id));
      return new Promise((resolve) => held.push({ id, answer: resolve }));
    },
  };
  return {
    book,
    asked,
    held,
    /** The signal each read got. */
    signals,
    set(next: Array<[KeyedProviderId, string]>): void {
      links = new Map(next);
    },
    /** Every later resolve answers at once. */
    answerAll(answer: (id: string) => Answer): void {
      auto = answer;
    },
  };
}

function settingsFile(search: string | null, firecrawl = false): void {
  mkdirSync(paths.root, { recursive: true });
  writeFileSync(paths.providers, JSON.stringify({ version: 1, search, firecrawl, checks: {} }));
}

function okFetch(status = 200): typeof fetch {
  return () =>
    Promise.resolve(
      new Response(JSON.stringify({ object: 'team', id: 'team-1' }), {
        status,
        headers: { 'content-type': 'application/json' },
      }),
    );
}

function service(
  links: ProviderLinks,
  over: { secrets?: MemorySecretStore; now?: () => number; fetch?: typeof fetch } = {},
) {
  const hooks = { changed: vi.fn(), keysChanged: vi.fn(), applyPending: () => false };
  const svc = new ProvidersService({
    paths,
    secrets: over.secrets ?? new MemorySecretStore(),
    fetch: over.fetch ?? (() => Promise.reject(new Error('no network'))),
    links,
    now: over.now ?? (() => Date.now()),
  });
  svc.attach(hooks);
  return { svc, hooks };
}

function provider(response: ProvidersResponse, id: string): ProviderState {
  const found = response.providers.find((p) => p.id === id);
  if (found === undefined) throw new Error(`missing provider ${id}`);
  return found;
}

/** Lets queued promise steps (and file writes) run. */
async function flush(): Promise<void> {
  for (let i = 0; i < 20; i++) await new Promise((resolve) => setImmediate(resolve));
}

describe('a linked key before any session', () => {
  it('reads the links at start but no value: a list, the summary and chatWeb ask 1Password nothing', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    const { svc } = service(links.book);
    await svc.settled();
    const listed = await svc.list();
    expect(provider(listed, 'exa')).toMatchObject({ linked: true, configured: true, selected: true });
    expect(provider(listed, 'brave')).toMatchObject({ linked: false, configured: false });
    expect(svc.summary()).toMatchObject({ search: 'exa' });
    expect(svc.chatWeb()).toEqual({ searchProvider: 'exa', searchKey: '', fetchProvider: 'exa', fetchKey: '' });
    expect(links.asked).toEqual([]);
    // The state holds only the flag: no book id, no place in 1Password.
    expect(Object.keys(provider(listed, 'exa')).sort()).toEqual(
      ['auth', 'check', 'checkedAt', 'configured', 'facts', 'id', 'linked', 'role', 'selected'].sort(),
    );
    expect(JSON.stringify(listed)).not.toContain('pb_00000001');
  });

  it('reads nothing for a linked provider not in use', async () => {
    settingsFile('duckduckgo');
    const links = fakeLinks();
    const { svc } = service(links.book);
    await svc.resolveLinked();
    expect(links.asked).toEqual([]);
  });
});

describe('resolveLinked, before a session starts or loads', () => {
  it('waits at most KEY_RESOLVE_WAIT_MS; a later answer becomes the key, a needle, and restarts the idle hosts', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    const { svc, hooks } = service(links.book);
    await svc.settled();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    let done = false;
    const ready = svc.resolveLinked().then(() => {
      done = true;
    });
    await flush();
    expect(links.asked).toEqual(['pb_00000001']);
    await vi.advanceTimersByTimeAsync(KEY_RESOLVE_WAIT_MS - 1);
    expect(done).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    await ready;
    expect(svc.chatWeb().searchKey).toBe('');

    // A second start while the read still runs: no second read, and no second wait.
    let again = false;
    void svc.resolveLinked().then(() => {
      again = true;
    });
    await flush();
    expect(again).toBe(true);
    expect(links.asked).toHaveLength(1);

    expect(hooks.changed).not.toHaveBeenCalled();
    links.held[0]!.answer({ value: `  ${LINKED}  ` });
    await flush();
    expect(svc.chatWeb()).toEqual({ searchProvider: 'exa', searchKey: LINKED, fetchProvider: 'exa', fetchKey: LINKED });
    expect(hooks.changed).toHaveBeenCalledTimes(1);
    expect(hooks.keysChanged).toHaveBeenCalledTimes(1);
    expect(svc.secretNeedles()).toContain(LINKED);
    expect(svc.keyNeedles()).toContainEqual({ provider: 'exa', key: LINKED });
    expect(JSON.stringify(await svc.list())).not.toContain(LINKED);

    // Known now: the next start asks nothing.
    await svc.resolveLinked();
    expect(links.asked).toHaveLength(1);
  });

  it('takes an answer in time with no restart, and reads each link once for search and page reading', async () => {
    settingsFile('exa', true);
    const links = fakeLinks([
      ['exa', 'pb_00000001'],
      ['firecrawl', 'pb_00000002'],
    ]);
    links.answerAll((id) => ({ value: `${LINKED}-${id}` }));
    const { svc, hooks } = service(links.book);
    await svc.resolveLinked();
    expect(links.asked.sort()).toEqual(['pb_00000001', 'pb_00000002']);
    expect(svc.chatWeb()).toEqual({
      searchProvider: 'exa',
      searchKey: `${LINKED}-pb_00000001`,
      fetchProvider: 'firecrawl',
      fetchKey: `${LINKED}-pb_00000002`,
    });
    expect(hooks.changed).not.toHaveBeenCalled();
  });

  it('after a failed read asks again only after KEY_RESOLVE_RETRY_MS; a value that is not a key is not used', async () => {
    settingsFile('exa');
    const clock = { now: 1_000_000 };
    const links = fakeLinks();
    links.answerAll(() => ({ code: 'denied' }));
    const { svc, hooks } = service(links.book, { now: () => clock.now });
    await svc.resolveLinked();
    expect(links.asked).toHaveLength(1);
    clock.now += KEY_RESOLVE_RETRY_MS - 1;
    await svc.resolveLinked();
    expect(links.asked).toHaveLength(1);
    clock.now += 1;
    links.answerAll(() => ({ value: 'has a space' }));
    await svc.resolveLinked();
    expect(links.asked).toHaveLength(2);
    expect(svc.chatWeb().searchKey).toBe('');
    clock.now += KEY_RESOLVE_RETRY_MS;
    links.answerAll(() => ({ value: LINKED }));
    await svc.resolveLinked();
    expect(svc.chatWeb().searchKey).toBe(LINKED);
    // Sessions started without it meanwhile: the hosts restart to take it.
    expect(hooks.changed).toHaveBeenCalledTimes(1);
  });

  it('answers when the book throws, with no key', async () => {
    settingsFile('exa');
    const { svc } = service({
      linked: () => Promise.resolve(new Map([['exa', 'pb_00000001']])),
      resolve: () => Promise.reject(new Error(`leaked ${LINKED}`)),
    });
    await svc.resolveLinked();
    expect(svc.chatWeb().searchKey).toBe('');
    expect(svc.secretNeedles()).toEqual([]);
  });
});

describe("resolveLinked for a paired peer's work (unlinkedOnly)", () => {
  it('asks 1Password nothing, waits for nothing, and the session goes on with no key', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    const { svc, hooks } = service(links.book);
    await svc.settled();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    let done = false;
    void svc.resolveLinked({ unlinkedOnly: true }).then(() => {
      done = true;
    });
    await flush();
    expect(done).toBe(true);
    expect(links.asked).toEqual([]);
    expect(svc.chatWeb()).toEqual({ searchProvider: 'exa', searchKey: '', fetchProvider: 'exa', fetchKey: '' });
    expect(hooks.changed).not.toHaveBeenCalled();
  });

  it('uses a value a Check on this Mac already read, and asks for no other', async () => {
    settingsFile('exa', true);
    const links = fakeLinks([
      ['exa', 'pb_00000001'],
      ['firecrawl', 'pb_00000002'],
    ]);
    links.answerAll((id) => ({ value: `${LINKED}-${id}` }));
    const { svc } = service(links.book, { fetch: okFetch() });
    await svc.validate('exa');
    expect(links.asked).toEqual(['pb_00000001']);
    await svc.resolveLinked({ unlinkedOnly: true });
    expect(links.asked).toEqual(['pb_00000001']);
    expect(svc.chatWeb()).toEqual({
      searchProvider: 'exa',
      searchKey: `${LINKED}-pb_00000001`,
      fetchProvider: 'firecrawl',
      fetchKey: '',
    });
  });

  it("a start on this Mac after a peer's still reads the key, and the peer's session is restarted to take it", async () => {
    settingsFile('exa');
    const links = fakeLinks();
    links.answerAll(() => ({ value: LINKED }));
    const { svc, hooks } = service(links.book);
    await svc.resolveLinked({ unlinkedOnly: true });
    expect(links.asked).toEqual([]);
    // No retry hold from the peer's start: nothing was asked.
    await svc.resolveLinked();
    expect(links.asked).toEqual(['pb_00000001']);
    expect(svc.chatWeb().searchKey).toBe(LINKED);
    expect(hooks.changed).toHaveBeenCalledTimes(1);
  });
});

describe('a link and the Keychain key', () => {
  it('wins over the Keychain key, which stays; the key routes answer 409 while linked', async () => {
    settingsFile('exa');
    const secrets = new MemorySecretStore();
    await secrets.set('exa', KEYCHAIN);
    const links = fakeLinks();
    links.answerAll(() => ({ value: LINKED }));
    const { svc } = service(links.book, { secrets });
    await svc.settled();
    expect(svc.chatWeb().searchKey).toBe('');
    await svc.resolveLinked();
    expect(svc.chatWeb().searchKey).toBe(LINKED);
    // Both stay needles: an old transcript may hold the Keychain key.
    expect(svc.secretNeedles().sort()).toEqual([LINKED, KEYCHAIN].sort());
    await expect(svc.putKey('exa', 'exa-new-key-0002')).rejects.toMatchObject({
      code: 'E_CONFLICT',
      reason: 'onepassword-linked',
    });
    await expect(svc.deleteKey('exa')).rejects.toMatchObject({ code: 'E_CONFLICT', reason: 'onepassword-linked' });
    expect(await secrets.get('exa')).toBe(KEYCHAIN);
  });

  it('on unlink falls back to the Keychain key and keeps the linked value as a needle', async () => {
    settingsFile('exa');
    const secrets = new MemorySecretStore();
    await secrets.set('exa', KEYCHAIN);
    const links = fakeLinks();
    links.answerAll(() => ({ value: LINKED }));
    const { svc, hooks } = service(links.book, { secrets });
    await svc.resolveLinked();
    links.set([]);
    await svc.linksChanged();
    expect(svc.chatWeb().searchKey).toBe(KEYCHAIN);
    expect(provider(await svc.list(), 'exa')).toMatchObject({ linked: false, configured: true, selected: true });
    expect(svc.secretNeedles()).toContain(LINKED);
    expect(hooks.changed).toHaveBeenCalledTimes(1);
  });
});

describe('linksChanged, after the book linked or unlinked a key', () => {
  it('turns a new link on like a saved key, and turns its provider off when it goes with no Keychain key', async () => {
    const links = fakeLinks([]);
    const { svc, hooks } = service(links.book);
    expect((await svc.list()).search).toBeNull();
    links.set([['brave', 'pb_00000003']]);
    await svc.linksChanged('brave');
    const linked = await svc.list();
    expect(linked.search).toBe('brave');
    expect(provider(linked, 'brave')).toMatchObject({ linked: true, configured: true, selected: true });
    expect(JSON.parse(readFileSync(paths.providers, 'utf8'))).toMatchObject({ search: 'brave' });
    expect(hooks.changed).toHaveBeenCalledTimes(1);
    expect(links.asked).toEqual([]);

    links.set([]);
    await svc.linksChanged();
    expect((await svc.list()).search).toBeNull();
    expect(JSON.parse(readFileSync(paths.providers, 'utf8'))).toMatchObject({ search: null });
    expect(hooks.changed).toHaveBeenCalledTimes(2);

    await svc.linksChanged();
    expect(hooks.changed).toHaveBeenCalledTimes(2);
  });

  it('drops the value of a changed link, and does not take a read of the old link that ends later', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    const { svc } = service(links.book);
    await svc.settled();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const ready = svc.resolveLinked();
    await flush();
    await vi.advanceTimersByTimeAsync(KEY_RESOLVE_WAIT_MS);
    await ready;
    links.set([['exa', 'pb_00000009']]);
    await svc.linksChanged();
    links.held[0]!.answer({ value: LINKED });
    await flush();
    expect(svc.chatWeb().searchKey).toBe('');
    links.answerAll(() => ({ value: `${LINKED}-new` }));
    await svc.resolveLinked();
    expect(links.asked).toEqual(['pb_00000001', 'pb_00000009']);
    expect(svc.chatWeb().searchKey).toBe(`${LINKED}-new`);
  });

  // Mutation: `dropLinked` forgets the read without aborting it → MAIN keeps its Touch ID prompt, reads a key nobody
  // takes, and holds the helper's one-call queue meanwhile.
  it('stops the read of a link that changes or goes, and a Check waiting on it answers the current state', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    const { svc } = service(links.book);
    await svc.settled();
    const starting = svc.resolveLinked({ signal: new AbortController().signal });
    await flush();
    expect(links.signals.map((signal) => signal.aborted)).toEqual([false]);
    links.set([['exa', 'pb_00000009']]);
    await svc.linksChanged();
    expect(links.signals.map((signal) => signal.aborted)).toEqual([true]);
    links.held[0]!.answer({ code: 'timed-out' });
    await starting;

    const checking = svc.validate('exa');
    await flush();
    expect(links.asked).toEqual(['pb_00000001', 'pb_00000009']);
    expect(links.signals.map((signal) => signal.aborted)).toEqual([true, false]);
    links.set([]);
    await svc.linksChanged();
    expect(links.signals.map((signal) => signal.aborted)).toEqual([true, true]);
    links.held[1]!.answer({ code: 'timed-out' });
    const checked = await checking;
    expect(checked.check).toBeNull();
    expect(provider(checked.providers, 'exa')).toMatchObject({ linked: false, configured: false });
    expect(links.asked).toHaveLength(2);
  });

  it('turns a new link on when it comes before the first use too, and leaves a link from before the start off', async () => {
    const links = fakeLinks([['brave', 'pb_00000003']]);
    const { svc, hooks } = service(links.book);
    links.set([
      ['brave', 'pb_00000003'],
      ['exa', 'pb_00000001'],
    ]);
    await svc.linksChanged('exa');
    expect(hooks.changed).toHaveBeenCalledTimes(1);
    const listed = await svc.list();
    expect(listed.search).toBe('exa');
    expect(provider(listed, 'brave')).toMatchObject({ linked: true, selected: false });
    // Firecrawl reads pages once linked, beside the search provider.
    links.set([
      ['brave', 'pb_00000003'],
      ['exa', 'pb_00000001'],
      ['firecrawl', 'pb_00000004'],
    ]);
    await svc.linksChanged('firecrawl');
    expect(await svc.list()).toMatchObject({ search: 'exa', firecrawl: true, fetch: 'firecrawl' });
    expect(links.asked).toEqual([]);
  });
});

describe('Check of a linked key', () => {
  it('reads it again from 1Password even when known, then checks it with the provider', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    links.answerAll(() => ({ value: LINKED }));
    const { svc } = service(links.book, { fetch: okFetch() });
    await svc.resolveLinked();
    const checked = await svc.validate('exa');
    expect(checked.check).toBe('ok');
    expect(provider(checked.providers, 'exa')).toMatchObject({ linked: true, check: 'ok' });
    expect(links.asked).toHaveLength(2);
    expect(JSON.stringify(checked)).not.toContain(LINKED);
  });

  it('asks 1Password inside the retry hold, says rejected for a value that is not a key, and a code is 503', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    links.answerAll(() => ({ code: 'denied' }));
    const { svc } = service(links.book, { fetch: okFetch(401) });
    await svc.resolveLinked();
    await expect(svc.validate('exa')).rejects.toMatchObject({ code: 'E_UNAVAILABLE', reason: 'onepassword-key' });
    expect(links.asked).toHaveLength(2);
    links.answerAll(() => ({ value: 'not a key' }));
    expect((await svc.validate('exa')).check).toBe('rejected');
    links.answerAll(() => ({ value: LINKED }));
    expect((await svc.validate('exa')).check).toBe('rejected');
    expect(svc.chatWeb().searchKey).toBe(LINKED);
  });

  it('names the SDK switch when 1Password refused the key with it off, and only then', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    const { svc } = service(links.book);
    await svc.settled();
    links.answerAll(() => ({ code: 'link-off' }));
    await expect(svc.validate('exa')).rejects.toMatchObject({ code: 'E_UNAVAILABLE', reason: 'onepassword-link-off' });
    for (const code of ['refused', 'channel', 'failed']) {
      links.answerAll(() => ({ code }));
      await expect(svc.validate('exa')).rejects.toMatchObject({ code: 'E_UNAVAILABLE', reason: 'onepassword-key' });
    }
  });

  it('gives up after KEY_CHECK_WAIT_MS with 503, and keeps the value that comes later', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    const { svc } = service(links.book);
    await svc.settled();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const checking = svc.validate('exa');
    const outcome = checking.then(
      () => 'answered',
      (error: unknown) => error,
    );
    await flush();
    await vi.advanceTimersByTimeAsync(KEY_CHECK_WAIT_MS);
    expect(await outcome).toMatchObject({ code: 'E_UNAVAILABLE', reason: 'onepassword-key' });
    links.held[0]!.answer({ value: LINKED });
    await flush();
    expect(svc.chatWeb().searchKey).toBe(LINKED);
  });

  it('drops the result of a Keychain key Check when the book links the provider meanwhile', async () => {
    settingsFile('exa');
    const secrets = new MemorySecretStore();
    await secrets.set('exa', KEYCHAIN);
    const links = fakeLinks([]);
    let answer: (response: Response) => void = () => {};
    const fetched = new Promise<Response>((resolve) => {
      answer = resolve;
    });
    const { svc } = service(links.book, { secrets, fetch: () => fetched });
    await svc.settled();
    const checking = svc.validate('exa');
    await flush();
    links.set([['exa', 'pb_00000001']]);
    await svc.linksChanged();
    answer(new Response('{}', { status: 401, headers: { 'content-type': 'application/json' } }));
    const checked = await checking;
    expect(checked.check).toBeNull();
    expect(provider(checked.providers, 'exa')).toMatchObject({ linked: true, check: null });
    expect(JSON.parse(readFileSync(paths.providers, 'utf8')).checks).toEqual({});
    expect(links.asked).toEqual([]);
  });

  it('a web result marks the linked key only while it is the current one', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    links.answerAll(() => ({ value: LINKED }));
    const { svc } = service(links.book);
    await svc.resolveLinked();
    svc.markKeyCheck('exa', 'rejected', 'exa-other-key-0003');
    await svc.settled();
    expect(provider(await svc.list(), 'exa').check).toBeNull();
    svc.markKeyCheck('exa', 'no-credit', LINKED);
    await svc.settled();
    expect(provider(await svc.list(), 'exa').check).toBe('no-credit');
  });
});

describe('the agent host', () => {
  it('waits for the linked key in use before it reads the web env of a new session', async () => {
    const links = fakeLinks();
    links.answerAll(() => ({ value: LINKED }));
    const fake = fakeService('chat-basic', {
      providers: (p) => {
        mkdirSync(p.root, { recursive: true });
        writeFileSync(p.providers, JSON.stringify({ version: 1, search: 'exa', firecrawl: false, checks: {} }));
        return new ProvidersService({
          paths: p,
          secrets: new MemorySecretStore(),
          fetch: () => Promise.reject(new Error('no network')),
          links: links.book,
        });
      },
    });
    try {
      await fake.service.create({ mode: 'chat', text: 'hello' });
      expect(links.asked).toEqual(['pb_00000001']);
      const created = fake.sent().find((m) => m.method === 'session/new');
      const env = ((created!.params as Json).mcpServers as Json[])[0]!.env as Array<{ name: string; value: string }>;
      expect(env.find((e) => e.name === 'MLX_WEB_SEARCH_PROVIDER')!.value).toBe('exa');
      expect(env.find((e) => e.name === 'MLX_WEB_SEARCH_KEY')!.value).toBe(LINKED);
      expect(JSON.stringify(fake.records().map((r) => r.argv))).not.toContain(LINKED);
    } finally {
      await fake.close();
    }
  }, 30_000);
});

describe('a turn stopped while it waits for the provider settings', () => {
  // Mutation: the turn's preparation is not told of the Stop (or `resolveLinked` reads past it) → the stopped turn
  // still asks 1Password for the key once the settings settle.
  it('asks 1Password nothing once the settings settle', async () => {
    const links = fakeLinks();
    links.answerAll(() => ({ value: LINKED }));
    /** The provider settings a turn waits for settle only when `gate` lets them, while it is set. */
    class HeldProviders extends ProvidersService {
      gate: Promise<void> | null = null;
      override async settled(): Promise<void> {
        await super.settled();
        await this.gate;
      }
    }
    let providers: HeldProviders | undefined;
    const fake = fakeService('chat-basic', {
      providers: (p) => {
        mkdirSync(p.root, { recursive: true });
        writeFileSync(p.providers, JSON.stringify({ version: 1, search: 'exa', firecrawl: false, checks: {} }));
        providers = new HeldProviders({
          paths: p,
          secrets: new MemorySecretStore(),
          fetch: () => Promise.reject(new Error('no network')),
          links: links.book,
        });
        return providers;
      },
    });
    try {
      const svc = fake.service;
      // A peer's start reads nothing, so the key is still to be read.
      const { conversation } = await svc.create({ mode: 'chat', text: 'hi' }, true);
      const id = conversation.id;
      const { ends, off } = turnEnds(svc, id);
      await until(() => ends() === 1, 10_000);
      expect(links.asked).toEqual([]);
      let release = (): void => {};
      providers!.gate = new Promise((resolve) => {
        release = resolve;
      });
      await svc.prompt(id, 'again');
      await flush();
      expect(await svc.cancel(id)).toEqual({ cancelled: true });
      await until(() => ends() === 2, 10_000);
      providers!.gate = null;
      release();
      await flush();
      expect(links.asked).toEqual([]);
      off();
    } finally {
      await fake.close();
    }
  }, 30_000);
});

describe('a Stop after the read of a linked key began', () => {
  // Mutations: `resolveLinked` does not hand its signal to the read, or the book drops it before MAIN → the stopped
  // turn's read still goes to MAIN once the account lookup answers.
  it("asks MAIN nothing when the Stop comes while the book looks up the key's account, and the next start reads at once", async () => {
    settingsFile('exa');
    await new BookStore(paths.passwordBook).change(() => ({
      ...emptyBook(),
      keys: [
        {
          id: 'pb_00000001',
          account: 'Personal',
          vaultId: 'v1',
          itemId: 'item-exa',
          sectionId: null,
          fieldId: 'credential',
          item: 'Exa',
          field: 'credential',
          vault: 'Personal',
          use: { kind: 'provider', provider: 'exa' },
          addedAt: 1,
        },
      ],
    }));
    let lookup: Promise<void> = Promise.resolve();
    const requests: Array<{ op: string; signal: AbortSignal | undefined }> = [];
    const book = new PasswordBookService({
      storePath: paths.passwordBook,
      control: (request, signal) => {
        requests.push({ op: request.op, signal });
        return Promise.resolve({ kind: 'key-secret', value: LINKED });
      },
      accounts: async () => {
        await lookup;
        return [{ id: 'Personal', label: 'Personal' }];
      },
    });
    const { svc } = service({
      linked: () => book.providerLinks(),
      resolve: (id, signal) => book.resolveKey(id, signal),
    });
    await svc.settled();
    let release = (): void => {};
    lookup = new Promise((resolve) => {
      release = resolve;
    });
    const stop = new AbortController();
    const stopped = svc.resolveLinked({ signal: stop.signal });
    await flush();
    stop.abort();
    release();
    await stopped;
    await flush();
    expect(requests).toEqual([]);
    expect(svc.chatWeb().searchKey).toBe('');
    // A read every caller left is not a failed one: the next start reads at once, and MAIN gets its signal.
    await svc.resolveLinked({ signal: new AbortController().signal });
    expect(requests.map((one) => [one.op, one.signal?.aborted])).toEqual([['resolve-key', false]]);
    expect(svc.chatWeb().searchKey).toBe(LINKED);
  });

  // Mutations: the first caller's Stop aborts the shared read, or a Check's read (no signal) can be aborted → the
  // other caller loses its key.
  it('ends a shared read only when its last caller is stopped; a Check never withdraws', async () => {
    settingsFile('exa');
    const links = fakeLinks();
    const { svc } = service(links.book);
    await svc.settled();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const first = new AbortController();
    const second = new AbortController();
    const firstRead = svc.resolveLinked({ signal: first.signal });
    const secondRead = svc.resolveLinked({ signal: second.signal });
    await flush();
    expect([links.asked, links.signals.map((one) => one.aborted)]).toEqual([['pb_00000001'], [false]]);
    first.abort();
    expect(links.signals[0]!.aborted).toBe(false);
    second.abort();
    expect(links.signals[0]!.aborted).toBe(true);
    // A stopped read is not joined: the next start begins its own while the stopped one has not answered.
    const third = new AbortController();
    const thirdRead = svc.resolveLinked({ signal: third.signal });
    await flush();
    expect(links.asked).toHaveLength(2);
    links.held[0]!.answer({ code: 'timed-out' });
    await flush();
    const checking = svc.validate('exa');
    await flush();
    expect(links.asked).toHaveLength(2);
    third.abort();
    expect(links.signals[1]!.aborted).toBe(false);
    links.held[1]!.answer({ value: LINKED });
    await flush();
    expect(svc.chatWeb().searchKey).toBe(LINKED);
    await vi.advanceTimersByTimeAsync(KEY_RESOLVE_WAIT_MS);
    await Promise.all([firstRead, secondRead, thirdRead, checking]);
    await svc.settled();
  });
});

describe("a paired peer's queued message", () => {
  it('is sent later with no 1Password read, and a message typed on this Mac then reads the key', async () => {
    const links = fakeLinks();
    links.answerAll(() => ({ value: LINKED }));
    let gate = '';
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        gate = join(String(scenario.recordTo), '..', 'gate');
        const end = [{ text: 'Done.', chunk: 5 }, { end: { stopReason: 'end_turn' } }];
        scenario.prompts = [
          { match: 'hold', steps: [{ holdOn: gate }, ...end] },
          { match: '', steps: end },
        ];
      },
      providers: (p) => {
        mkdirSync(p.root, { recursive: true });
        writeFileSync(p.providers, JSON.stringify({ version: 1, search: 'exa', firecrawl: false, checks: {} }));
        return new ProvidersService({
          paths: p,
          secrets: new MemorySecretStore(),
          fetch: () => Promise.reject(new Error('no network')),
          links: links.book,
        });
      },
    });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'hold first' }, true);
      const id = conversation.id;
      let ends = 0;
      const off = svc.watchConversation(id, (event) => {
        if (event.type === 'turn' && event.turn === null) ends += 1;
      });
      expect(await svc.prompt(id, 'second', [], undefined, 'queue', true)).toEqual({ queued: expect.any(String) });
      writeFileSync(gate, '');
      await until(() => ends === 2, 10_000);
      expect(links.asked).toEqual([]);
      await svc.prompt(id, 'third');
      await until(() => ends === 3, 10_000);
      expect(links.asked).toEqual(['pb_00000001']);
      off();
    } finally {
      await fake.close();
    }
  }, 30_000);
});

/** A Chat service on the fake agent with Exa linked: `hold` waits for the gate file, any other prompt ends at once. */
function linkedChat(): { fake: FakeService; links: ReturnType<typeof fakeLinks>; gate: () => string } {
  const links = fakeLinks();
  links.answerAll(() => ({ value: LINKED }));
  let gate = '';
  const fake = fakeService('chat-basic', {
    mutate: (scenario) => {
      gate = join(String(scenario.recordTo), '..', 'gate');
      const end = [{ text: 'Done.', chunk: 5 }, { end: { stopReason: 'end_turn' } }];
      scenario.prompts = [
        { match: 'hold', steps: [{ holdOn: gate }, ...end] },
        { match: '', steps: end },
      ];
    },
    providers: (p) => {
      mkdirSync(p.root, { recursive: true });
      writeFileSync(p.providers, JSON.stringify({ version: 1, search: 'exa', firecrawl: false, checks: {} }));
      return new ProvidersService({
        paths: p,
        secrets: new MemorySecretStore(),
        fetch: () => Promise.reject(new Error('no network')),
        links: links.book,
      });
    },
  });
  return { fake, links, gate: () => gate };
}

/** Counts the ends of the conversation's turns from now. */
function turnEnds(svc: FakeService['service'], id: string): { ends: () => number; off: () => void } {
  let ends = 0;
  const off = svc.watchConversation(id, (event) => {
    if (event.type === 'turn' && event.turn === null) ends += 1;
  });
  return { ends: () => ends, off };
}

function promptTexts(fake: FakeService): string[] {
  return fake
    .sent()
    .filter((m) => m.method === 'session/prompt')
    .map((m) => (((m.params as Json).prompt as Json[])[0]!.text as string) ?? '');
}

describe('the rows a paired peer let go or gave its words', () => {
  // Mutation: `queueRelease` leaves the rows unmarked → the row goes as this Mac's turn and reads the key.
  it("a peer's Send next while an answer runs: each row it let go goes later with no 1Password read", async () => {
    const { fake, links, gate } = linkedChat();
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'hold first' }, true);
      const id = conversation.id;
      const turns = turnEnds(svc, id);
      expect(await svc.prompt(id, 'second', [], undefined, 'queue')).toEqual({ queued: expect.any(String) });
      expect(await svc.prompt(id, 'third', [], undefined, 'queue')).toEqual({ queued: expect.any(String) });
      // The Stop holds the list; a peer's answer runs when the peer presses Send next.
      await until(() => promptTexts(fake).length === 1, 10_000);
      await svc.cancel(id);
      await until(() => turns.ends() === 1, 10_000);
      await svc.prompt(id, 'hold again', [], undefined, undefined, true);
      await svc.queueRelease(id, true);
      writeFileSync(gate(), '');
      await until(() => turns.ends() === 4, 10_000);
      expect(promptTexts(fake)).toEqual(['hold first', 'hold again', 'second', 'third']);
      expect(links.asked).toEqual([]);
      await svc.prompt(id, 'fourth');
      await until(() => turns.ends() === 5, 10_000);
      expect(links.asked).toEqual(['pb_00000001']);
      turns.off();
    } finally {
      await fake.close();
    }
  }, 30_000);

  it("a peer's Send next while a row is open for edit: the row goes when the edit ends, with no 1Password read", async () => {
    const { fake, links } = linkedChat();
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'hold first' }, true);
      const id = conversation.id;
      const turns = turnEnds(svc, id);
      const queued = (await svc.prompt(id, 'second', [], undefined, 'queue')) as { queued: string };
      await until(() => promptTexts(fake).length === 1, 10_000);
      await svc.cancel(id);
      await until(() => turns.ends() === 1, 10_000);
      await svc.queueEdit(id, queued.queued, { editing: true });
      await svc.queueRelease(id, true);
      await svc.queueEdit(id, queued.queued, { editing: false });
      await until(() => turns.ends() === 2, 10_000);
      expect(promptTexts(fake)).toEqual(['hold first', 'second']);
      expect(links.asked).toEqual([]);
      turns.off();
    } finally {
      await fake.close();
    }
  }, 30_000);

  // Mutation: `queueEdit` drops the peer's mark → this Mac's row with the peer's words reads the key.
  it("a peer's words for a row this Mac typed make it the peer's", async () => {
    const { fake, links, gate } = linkedChat();
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'hold first' }, true);
      const id = conversation.id;
      const turns = turnEnds(svc, id);
      const queued = (await svc.prompt(id, 'second', [], undefined, 'queue')) as { queued: string };
      await svc.queueEdit(id, queued.queued, { text: 'the peer words' }, true);
      writeFileSync(gate(), '');
      await until(() => turns.ends() === 2, 10_000);
      expect(promptTexts(fake)).toEqual(['hold first', 'the peer words']);
      expect(links.asked).toEqual([]);
      turns.off();
    } finally {
      await fake.close();
    }
  }, 30_000);

  // Mutation: the store drops the mark → after the restart this Mac's Send next reads the key for the peer's row.
  it("a row the peer typed stays the peer's over a restart: this Mac's Send next sends it with no 1Password read", async () => {
    const { fake, links } = linkedChat();
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'hold first' }, true);
      const id = conversation.id;
      await until(() => promptTexts(fake).length === 1, 10_000);
      expect(await svc.prompt(id, 'second', [], undefined, 'queue', true)).toEqual({ queued: expect.any(String) });
      // Close ends only after the rows are written.
      await svc.close();

      const svc2 = fake.restart();
      const turns = turnEnds(svc2, id);
      await svc2.queueRelease(id);
      await until(() => turns.ends() === 1, 10_000);
      expect(promptTexts(fake)).toEqual(['hold first', 'second']);
      expect(links.asked).toEqual([]);
      turns.off();
    } finally {
      await fake.close();
    }
  }, 30_000);
});

describe('Export for debug after a restart', () => {
  it('says a key may be missing while a link, in use or not, was not read from 1Password in this run', async () => {
    const links = fakeLinks([
      ['exa', 'pb_00000001'],
      ['firecrawl', 'pb_00000002'],
    ]);
    links.answerAll((id) => ({ value: `${LINKED}-${id}` }));
    const made: { svc: ProvidersService | null } = { svc: null };
    const fake = fakeService('chat-basic', {
      providers: (p) => {
        mkdirSync(p.root, { recursive: true });
        writeFileSync(p.providers, JSON.stringify({ version: 1, search: 'exa', firecrawl: false, checks: {} }));
        made.svc = new ProvidersService({
          paths: p,
          secrets: new MemorySecretStore(),
          fetch: okFetch(),
          links: links.book,
        });
        return made.svc;
      },
    });
    try {
      // Nothing read the links yet: an old transcript may hold either value, and neither is a needle.
      const before = await fake.service.exportNeedles();
      expect(before.complete).toBe(false);
      expect(links.asked).toEqual([]);
      const svc = made.svc!;
      await svc.resolveLinked();
      // Firecrawl is linked but not in use: only a Check reads it.
      expect((await fake.service.exportNeedles()).complete).toBe(false);
      await svc.validate('firecrawl');
      const after = await fake.service.exportNeedles();
      expect(after.complete).toBe(true);
      expect(after.needles).toEqual(expect.arrayContaining([`${LINKED}-pb_00000001`, `${LINKED}-pb_00000002`]));
    } finally {
      await fake.close();
    }
  }, 30_000);
});
