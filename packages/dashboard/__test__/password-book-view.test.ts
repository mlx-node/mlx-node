/**
 * Pure rules of the Password book: the Integrations row's link line and Remove note, the page's login rows, and the Add
 * from 1Password panel's list, picks and error texts.
 */

import { describe, expect, it } from 'vite-plus/test';

import { KEY_HOST_GONE } from '../src/onepassword/book-service.js';
import type { SavedRemoteHost } from '../src/remote/types.js';
import { fill } from '../ui/src/lib/chat-strings.js';
import { storeText } from '../ui/src/lib/gmail-view.js';
import { INTEGRATIONS } from '../ui/src/lib/integrations-strings.js';
import {
  BOOK_KEYS_MAX,
  BOOK_PICKS_MAX,
  BOOK_USERNAMES_MAX,
  type BookCandidate,
  type BookCandidates,
  type BookKey,
  type BookLoginView,
  type OnePasswordHelperCode,
  type OnePasswordHelperField,
  type PasswordBookState,
} from '../ui/src/lib/onepassword-types.js';
import {
  accountRemoveNote,
  addCount,
  addEnd,
  addErrorText,
  bookAddInputs,
  bookLinkLine,
  candidateErrorText,
  candidateRows,
  chipTooltip,
  codeLine,
  defaultKeyField,
  keptPicks,
  keyAddErrorText,
  keyAddInput,
  keyFieldOptions,
  keyFieldValue,
  keyPath,
  hostTokenNote,
  hostUseValue,
  keyRemoveNote,
  keyRowModel,
  keyUseOptions,
  linkedPaths,
  fieldsFailure,
  listFailure,
  usernameAsks,
  withUsernames,
  loginRowModel,
  loginsNote,
  methodChips,
  pickKey,
  providerKey,
  remoteKey,
  removeFocus,
  serverEndpoint,
  titleLetter,
} from '../ui/src/lib/password-book-view.js';
import { PROVIDERS } from '../ui/src/lib/providers-strings.js';
import { linkedKeyText } from '../ui/src/lib/providers-view.js';

const OP = INTEGRATIONS.onePassword;
const BOOK = INTEGRATIONS.book;

function login(change: Partial<BookLoginView> = {}): BookLoginView {
  return {
    id: 'pb_0000000a',
    account: 'Personal',
    vaultId: 'v1',
    itemId: 'github',
    title: 'GitHub',
    username: 'octocat',
    vault: 'Personal',
    websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
    methods: { password: true, otp: true, passkey: false },
    addedAt: 1,
    host: 'github.com',
    https: true,
    missing: false,
    ...change,
  };
}

function book(logins: BookLoginView[], change: Partial<PasswordBookState> = {}): PasswordBookState {
  return {
    available: true,
    connected: true,
    settings: { peek: true, agents: false },
    logins,
    keys: [],
    ...change,
  };
}

function key(change: Partial<BookKey> = {}): BookKey {
  return {
    id: 'pb_000000e1',
    account: 'Personal',
    vaultId: 'v1',
    itemId: 'exa',
    sectionId: null,
    fieldId: 'credential',
    item: 'Exa API',
    field: 'credential',
    vault: 'Personal',
    use: { kind: 'provider', provider: 'exa' },
    addedAt: 1,
    ...change,
  };
}

function candidate(change: Partial<BookCandidate> = {}): BookCandidate {
  return {
    vaultId: 'v1',
    itemId: 'github',
    title: 'GitHub',
    username: null,
    host: 'github.com',
    vault: 'Personal',
    inBook: false,
    ...change,
  };
}

/** The board's panel: GitHub in the book, then GitHub Enterprise, GitLab, Gitea home, and Figma, which `git` hides. */
const BOARD: BookCandidates = {
  kind: 'logins',
  accounts: [
    {
      account: 'Personal',
      label: 'Personal',
      error: null,
      items: [
        candidate({ inBook: true }),
        candidate({ itemId: 'ghe', title: 'GitHub Enterprise', host: 'git.example.co' }),
        candidate({ itemId: 'gitlab', title: 'GitLab', host: 'gitlab.com' }),
        candidate({ itemId: 'gitea', title: 'Gitea home', host: 'git.home.arpa' }),
        candidate({ itemId: 'figma', title: 'Figma', host: 'figma.com' }),
      ],
    },
  ],
};

describe('the Integrations row', () => {
  it('says the board description on each system through the device word', () => {
    expect(storeText(INTEGRATIONS.description, {}, 'mac')).toBe(
      'Apps Portato can use in Chat, Work, Personal and Peek. Each one talks to its own service from this Mac.',
    );
    expect(storeText(INTEGRATIONS.description, {}, 'windows')).toContain('from this PC.');
    expect(storeText(INTEGRATIONS.description, {}, 'linux')).toContain('from this computer.');
  });

  it('counts logins and API keys on the link, with singulars, and says Empty for none', () => {
    const six = Array.from({ length: 6 }, (_, i) => login({ id: `pb_0000000${i}` }));
    expect(bookLinkLine(book(six))).toBe('6 logins');
    expect(bookLinkLine(book([login()]))).toBe('1 login');
    expect(bookLinkLine(book([]))).toBe('Empty');
    const withKeys = (keys: number, logins: BookLoginView[]): PasswordBookState =>
      book(logins, { keys: Array.from({ length: keys }, (_, i) => key({ id: `pb_000000f${i}` })) });
    expect(bookLinkLine(withKeys(2, six))).toBe('6 logins, 2 API keys');
    expect(bookLinkLine(withKeys(1, [login()]))).toBe('1 login, 1 API key');
    expect(bookLinkLine(withKeys(2, []))).toBe('2 API keys');
    expect(`${BOOK.title}${fill(BOOK.linkSummary, { summary: bookLinkLine(withKeys(2, six)) })}`).toBe(
      'Password book · 6 logins, 2 API keys',
    );
  });

  it('says on Remove of an account how many book items go with it', () => {
    const state = book([
      login(),
      login({ id: 'pb_0000000b', itemId: 'bank' }),
      login({ id: 'pb_0000000c', account: 'Work' }),
    ]);
    expect(accountRemoveNote(state, 'Personal')).toBe(
      'Portato forgets this account. Nothing changes in 1Password. Portato also forgets its 2 Password book items.',
    );
    expect(accountRemoveNote(state, 'Work')).toBe(
      'Portato forgets this account. Nothing changes in 1Password. Portato also forgets its 1 Password book item.',
    );
    expect(accountRemoveNote(state, 'Other')).toBe(OP.removeNote);
    expect(accountRemoveNote(undefined, 'Personal')).toBe(OP.removeNote);
    // The account's API keys go with it too.
    const withKeys = book([login()], { keys: [key(), key({ id: 'pb_000000e2', account: 'Work' })] });
    expect(accountRemoveNote(withKeys, 'Personal')).toBe(
      'Portato forgets this account. Nothing changes in 1Password. Portato also forgets its 2 Password book items.',
    );
    expect(accountRemoveNote(withKeys, 'Work')).toBe(
      'Portato forgets this account. Nothing changes in 1Password. Portato also forgets its 1 Password book item.',
    );
  });

  it('keeps the board copy of the row additions', () => {
    expect([OP.canSee, OP.canFill, OP.canReadKey]).toEqual([
      'See the titles, usernames and websites of your logins',
      'Fill a password or one-time code in Peek after you approve it',
      'Read an API key that you link to a 1Password item',
    ]);
    expect([OP.peekSwitch, OP.peekSwitchNote, OP.agentsSwitch, OP.agentsSwitchNote]).toEqual([
      'Sign in from Peek',
      'Show the key button when a page has a sign-in form.',
      'Agents can ask to sign in',
      'Chat and Work can ask to fill a login from your Password book. You approve each fill.',
    ]);
  });
});

describe('a login row', () => {
  it('shows the board row: letter, title, username, host and vault, method chips', () => {
    expect(loginRowModel(login())).toEqual({
      letter: 'G',
      title: 'GitHub',
      username: 'octocat',
      line: 'github.com · Personal',
      warn: false,
      chips: ['Password', 'One-time code'],
    });
  });

  it('takes the letter from the title: first character, upper case, ? for an empty title', () => {
    expect(titleLetter('figma')).toBe('F');
    expect(titleLetter('  hugging Face')).toBe('H');
    expect(titleLetter('1Password test')).toBe('1');
    expect(titleLetter('élan')).toBe('É');
    expect(titleLetter('😀 smile')).toBe('😀');
    expect(titleLetter('ßeta')).toBe('S');
    expect(titleLetter('')).toBe('?');
    expect(titleLetter('   ')).toBe('?');
    expect(loginRowModel(login({ title: '' })).letter).toBe('?');
  });

  it('orders the method chips password, one-time code, passkey, and shows none for none', () => {
    expect(methodChips({ password: true, otp: true, passkey: true })).toEqual(['Password', 'One-time code', 'Passkey']);
    expect(methodChips({ password: false, otp: false, passkey: true })).toEqual(['Passkey']);
    expect(methodChips({ password: false, otp: true, passkey: false })).toEqual(['One-time code']);
    expect(methodChips({ password: false, otp: false, passkey: false })).toEqual([]);
  });

  it('gives the Passkey chip a tooltip, which on macOS says it is not there yet', () => {
    const passkey = methodChips({ password: false, otp: false, passkey: true })[0] ?? '';
    expect(chipTooltip(passkey, 'windows')).toBe('Signs in through the system window. Portato never reads a passkey.');
    expect(chipTooltip(passkey, 'linux')).toBe('Signs in through the system window. Portato never reads a passkey.');
    expect(chipTooltip(passkey, 'mac')).toBe(
      'Signs in through the system window. Portato never reads a passkey. Not yet on macOS.',
    );
    expect(BOOK.passkeyTipMac).toBe(`${BOOK.passkeyTip} Not yet on macOS.`);
    for (const chip of methodChips({ password: true, otp: true, passkey: false })) {
      for (const os of ['mac', 'windows', 'linux'] as const) expect(chipTooltip(chip, os)).toBeNull();
    }
  });

  it('warns when no website can fill, and shows that host with http://', () => {
    const router = loginRowModel(
      login({
        title: 'Home router',
        username: 'admin',
        websites: [{ url: 'http://192.168.1.1', autofill: 'exact' }],
        methods: { password: true, otp: false, passkey: false },
        host: '192.168.1.1',
        https: false,
      }),
    );
    expect(router).toMatchObject({
      letter: 'H',
      line: 'http://192.168.1.1 · Personal',
      warn: true,
      chips: ['Password'],
    });
    expect(BOOK.notHttps).toBe('Not https: no fill');
  });

  it('shows the vault alone with no host, and no username part with none', () => {
    const bare = loginRowModel(login({ websites: [], host: null, username: null }));
    expect(bare).toMatchObject({ line: 'Personal', username: null, warn: false });
  });

  it('says agents can ask only while the switch is on', () => {
    expect(loginsNote(book([]))).toBeNull();
    expect(loginsNote(book([], { settings: { peek: true, agents: true } }))).toBe('Agents can ask for these');
  });
});

describe('the Remove dialog', () => {
  it('gives the focus back to the row on Keep, to Add after a removal, and to the page while Add is off', () => {
    expect(removeFocus(false, true, true)).toBe('opener');
    expect(removeFocus(false, true, false)).toBe('opener');
    // The row is still leaving (its exit runs with the dialog's): a removal never sends the focus there.
    expect(removeFocus(true, true, true)).toBe('add');
    expect(removeFocus(false, false, true)).toBe('add');
    // No account connected: Add is disabled and cannot take the focus.
    expect(removeFocus(true, true, false)).toBe('page');
    expect(removeFocus(false, false, false)).toBe('page');
  });
});

describe('the Add from 1Password panel', () => {
  it('lists the board rows: In the book checked and off, the vault title as the note', () => {
    const [group] = candidateRows(BOARD, '');
    expect(group?.group).toBeNull();
    expect(group?.error).toBeNull();
    expect(group?.rows.map((row) => [row.title, row.host, row.note, row.disabled])).toEqual([
      ['GitHub', 'github.com', 'In the book', true],
      ['GitHub Enterprise', 'git.example.co', 'Personal', false],
      ['GitLab', 'gitlab.com', 'Personal', false],
      ['Gitea home', 'git.home.arpa', 'Personal', false],
      ['Figma', 'figma.com', 'Personal', false],
    ]);
    expect(group?.rows[1]).toMatchObject({ account: 'Personal', key: pickKey('Personal', 'v1', 'ghe') });
  });

  it('filters title and host by a case-blind substring', () => {
    const titles = (query: string): string[] =>
      candidateRows(BOARD, query).flatMap((group) => group.rows.map((row) => row.title));
    expect(titles('git')).toEqual(['GitHub', 'GitHub Enterprise', 'GitLab', 'Gitea home']);
    expect(titles('  GIT  ')).toEqual(titles('git'));
    expect(titles('EXAMPLE.CO')).toEqual(['GitHub Enterprise']);
    expect(titles('home')).toEqual(['Gitea home']);
    expect(titles('zzz')).toEqual([]);
    const noHost: BookCandidates = {
      ...BOARD,
      accounts: [{ ...BOARD.accounts[0]!, items: [candidate({ host: null, title: 'Wi-Fi' })] }],
    };
    expect(candidateRows(noHost, 'github')[0]?.rows).toEqual([]);
    expect(candidateRows(noHost, 'wi-')[0]?.rows.map((row) => row.title)).toEqual(['Wi-Fi']);
  });

  it('tells logins for one site apart by username: in the search, case-blind, and in the pick name', () => {
    const microsoft: BookCandidates = {
      kind: 'logins',
      accounts: [
        {
          account: 'Personal',
          label: 'Personal',
          error: null,
          items: [
            candidate({ itemId: 'ms1', title: 'Microsoft', host: 'live.com', username: 'Pat@Outlook.com' }),
            candidate({ itemId: 'ms2', title: 'Microsoft', host: 'live.com', username: 'pat.work@contoso.com' }),
            candidate({ itemId: 'ms3', title: 'Microsoft', host: 'live.com', username: null }),
          ],
        },
      ],
    };
    const found = (query: string): string[] =>
      candidateRows(microsoft, query).flatMap((group) => group.rows.map((row) => row.itemId));
    expect(found('outlook')).toEqual(['ms1']);
    expect(found('  PAT.WORK@  ')).toEqual(['ms2']);
    expect(found('pat')).toEqual(['ms1', 'ms2']);
    expect(found('live.com')).toEqual(['ms1', 'ms2', 'ms3']);
    expect(candidateRows(microsoft, '')[0]?.rows.map((row) => [row.username, row.label])).toEqual([
      ['Pat@Outlook.com', 'Add Microsoft, Pat@Outlook.com'],
      ['pat.work@contoso.com', 'Add Microsoft, pat.work@contoso.com'],
      [null, 'Add Microsoft'],
    ]);
    expect(fill(BOOK.addItemUser, { title: 'T', username: 'u' })).toBe('Add T, u');
    expect(BOOK.titleLine).toBe(' · {username}');
  });

  it('groups rows under the account label with more than one account, and keeps a failing account with its code', () => {
    const two: BookCandidates = {
      kind: 'logins',
      accounts: [BOARD.accounts[0]!, { account: 'A1B2', label: 'team.1password.com', items: [], error: 'link-off' }],
    };
    const groups = candidateRows(two, 'git');
    expect(groups.map((group) => [group.group, group.error, group.rows.length])).toEqual([
      ['Personal', null, 4],
      ['team.1password.com', 'link-off', 0],
    ]);
    expect(candidateErrorText('link-off')).toBe(OP.linkOff);
  });

  it('says what each code means in its own line, never 1Password text, and names the code under it', () => {
    const lines: Array<[OnePasswordHelperCode, string]> = [
      ['link-off', OP.linkOff],
      ['timed-out', '1Password did not answer in time.'],
      ['rate-limited', '1Password asked Portato to slow down. Try again in a minute.'],
      ['channel', 'Portato lost its link to 1Password.'],
      ['expired', 'Portato lost its link to 1Password.'],
      ['refused', '1Password refused the request.'],
      ['not-allowed', '1Password refused the request.'],
      ['busy', '1Password is busy with another request.'],
      ['failed', '1Password could not list this account.'],
      ['not-found', '1Password could not list this account.'],
      ['no-field', '1Password could not list this account.'],
    ];
    for (const [code, line] of lines) {
      expect(candidateErrorText(code)).toBe(line);
      expect(codeLine(code)).toBe(`Code: ${code}`);
    }
    // The panel no longer says Connect's line about the SDK's message.
    for (const [code] of lines) expect(candidateErrorText(code)).not.toContain("SDK's message");
  });

  it('says why the whole list or an item failed, with the code only when the reason is one', () => {
    expect(listFailure('link-off')).toEqual({ text: OP.linkOff, code: 'Code: link-off' });
    expect(listFailure('timed-out')).toEqual({ text: '1Password did not answer in time.', code: 'Code: timed-out' });
    expect(listFailure('failed')).toEqual({ text: '1Password could not list this account.', code: 'Code: failed' });
    for (const reason of ['onepassword-unavailable', undefined, 'toString']) {
      expect(listFailure(reason)).toEqual({ text: '1Password could not list this account.', code: null });
    }
    expect(fieldsFailure('busy')).toEqual({ text: '1Password is busy with another request.', code: 'Code: busy' });
    expect(fieldsFailure('failed')).toEqual({ text: '1Password could not read this item.', code: 'Code: failed' });
    expect(fieldsFailure('not-found')).toEqual({
      text: '1Password could not read this item.',
      code: 'Code: not-found',
    });
    expect(fieldsFailure(undefined)).toEqual({ text: '1Password could not read this item.', code: null });
  });

  it('notes under an account only when its usernames were asked for and not given, never for a failed account', () => {
    expect(BOOK.usernamesNote).toBe('Usernames could not be read.');
    const account = BOARD.accounts[0]!;
    const notes = (candidates: BookCandidates, unread: ReadonlySet<string>, query = ''): Array<string | null> =>
      candidateRows(candidates, query, unread).map((group) => group.usernamesNote);
    expect(notes(BOARD, new Set())).toEqual([null]);
    expect(candidateRows(BOARD, '').map((group) => group.usernamesNote)).toEqual([null]);
    expect(notes(BOARD, new Set(['Personal']))).toEqual([BOOK.usernamesNote]);
    // It stays while a search hides every row.
    expect(notes(BOARD, new Set(['Personal']), 'zzz')).toEqual([BOOK.usernamesNote]);
    expect(notes(BOARD, new Set(['Work']))).toEqual([null]);
    const failed: BookCandidates = { kind: 'logins', accounts: [{ ...account, items: [], error: 'timed-out' }] };
    expect(notes(failed, new Set(['Personal']))).toEqual([null]);
  });

  describe('the usernames the panel asks for', () => {
    const listOf = (...accounts: BookCandidates['accounts']): BookCandidates => ({ kind: 'logins', accounts });
    const account = (name: string, items: BookCandidate[]): BookCandidates['accounts'][number] => ({
      account: name,
      label: name,
      error: null,
      items,
    });

    it('asks, per account, for the rows that share a title (case-blind, trimmed) or a host, and only those', () => {
      const asks = usernameAsks(
        listOf(
          account('Personal', [
            candidate({ itemId: 'ms1', title: 'Microsoft', host: 'live.com' }),
            candidate({ itemId: 'ms2', title: ' microsoft ', host: 'login.live.com' }),
            candidate({ itemId: 'solo', title: 'Solo', host: 'solo.test' }),
            candidate({ itemId: 'mail1', title: 'Home mail', host: 'mail.example.com', vaultId: 'v1' }),
            candidate({ itemId: 'mail2', title: 'Work mail', host: 'mail.example.com', vaultId: 'v2', inBook: true }),
            candidate({ itemId: 'nohost1', title: 'Router', host: null }),
            candidate({ itemId: 'nohost2', title: 'NAS', host: null }),
          ]),
          // One look-alike each across two accounts: each account is its own list.
          account('Work', [
            candidate({ itemId: 'gh', title: 'GitHub', host: 'github.com' }),
            candidate({ itemId: 'figma', title: 'Figma', host: 'figma.com' }),
          ]),
          account('Team', [
            candidate({ itemId: 'gh1', title: 'GitHub' }),
            candidate({ itemId: 'gh2', title: 'GitHub' }),
          ]),
        ),
      );
      expect(asks).toEqual([
        {
          account: 'Personal',
          items: [
            { vaultId: 'v1', itemId: 'ms1' },
            { vaultId: 'v1', itemId: 'ms2' },
            { vaultId: 'v1', itemId: 'mail1' },
            { vaultId: 'v2', itemId: 'mail2' },
          ],
        },
        {
          account: 'Team',
          items: [
            { vaultId: 'v1', itemId: 'gh1' },
            { vaultId: 'v1', itemId: 'gh2' },
          ],
        },
      ]);
    });

    it(`asks at most ${BOOK_USERNAMES_MAX} rows of an account, in list order, and nothing for keys or a failed account`, () => {
      const many = Array.from({ length: BOOK_USERNAMES_MAX + 20 }, (_, i) =>
        candidate({ itemId: `s${i}`, title: 'Same', host: null }),
      );
      const asks = usernameAsks(listOf(account('Personal', many)));
      expect(asks).toHaveLength(1);
      expect(asks[0]!.items.map((item) => item.itemId)).toEqual(
        many.slice(0, BOOK_USERNAMES_MAX).map((item) => item.itemId),
      );
      expect(usernameAsks({ kind: 'keys', accounts: [account('Personal', many)] })).toEqual([]);
      expect(usernameAsks(listOf({ ...account('Personal', many), error: 'timed-out' }))).toEqual([]);
      expect(usernameAsks(listOf(account('Personal', many.slice(0, 1))))).toEqual([]);
    });

    it("puts each username given on its account's row, which search then finds, and leaves the rest alone", () => {
      const twice = listOf(
        account('Personal', [
          candidate({ itemId: 'ms1', title: 'Microsoft' }),
          candidate({ itemId: 'ms2', title: 'Microsoft' }),
          candidate({ itemId: 'ms3', title: 'Microsoft' }),
        ]),
        account('Work', [candidate({ itemId: 'ms1', title: 'Microsoft' })]),
      );
      const merged = withUsernames(twice, 'Personal', {
        usernames: [
          { vaultId: 'v1', itemId: 'ms1', username: 'pat@outlook.com' },
          { vaultId: 'v1', itemId: 'ms2', username: null },
          { vaultId: 'v9', itemId: 'ms3', username: 'other-vault' },
        ],
      });
      expect(merged.accounts.map((entry) => entry.items.map((item) => item.username))).toEqual([
        ['pat@outlook.com', null, null],
        [null],
      ]);
      expect(withUsernames(twice, 'Personal', { usernames: [] })).toBe(twice);
      const rows = candidateRows(merged, 'OUTLOOK');
      expect(rows.map((group) => group.rows.map((row) => [row.itemId, row.label]))).toEqual([
        [['ms1', 'Add Microsoft, pat@outlook.com']],
        [],
      ]);
    });
  });

  it('counts the picks on its button', () => {
    expect(addCount(new Set())).toBe('Add');
    expect(addCount(new Set(['a']))).toBe('Add 1');
    expect(addCount(new Set(['a', 'b']))).toBe('Add 2');
  });

  it('adds the picks per account in list order, never one in the book, at most 50 a call', () => {
    const many: BookCandidates = {
      kind: 'logins',
      accounts: [
        {
          account: 'Personal',
          label: 'Personal',
          error: null,
          items: Array.from({ length: 52 }, (_, i) => candidate({ itemId: `i${i}`, title: `Item ${i}` })),
        },
        {
          account: 'Work',
          label: 'Work',
          error: null,
          items: [candidate({ vaultId: 'w', itemId: 'x', inBook: true }), candidate({ vaultId: 'w', itemId: 'y' })],
        },
      ],
    };
    const selected = new Set([
      pickKey('Work', 'w', 'y'),
      pickKey('Work', 'w', 'x'),
      ...Array.from({ length: 52 }, (_, i) => pickKey('Personal', 'v1', `i${51 - i}`)),
    ]);
    const inputs = bookAddInputs(many, selected);
    expect(inputs.map((input) => [input.account, input.picks.length])).toEqual([
      ['Personal', BOOK_PICKS_MAX],
      ['Personal', 2],
      ['Work', 1],
    ]);
    expect(inputs[0]?.picks[0]).toEqual({ vaultId: 'v1', itemId: 'i0' });
    expect(inputs[1]?.picks).toEqual([
      { vaultId: 'v1', itemId: 'i50' },
      { vaultId: 'v1', itemId: 'i51' },
    ]);
    expect(inputs[2]?.picks).toEqual([{ vaultId: 'w', itemId: 'y' }]);
    expect(bookAddInputs(many, new Set())).toEqual([]);
  });

  it('keeps the picks a list read again still offers outside the book', () => {
    const picked = new Set([
      pickKey('Personal', 'v1', 'ghe'),
      pickKey('Personal', 'v1', 'gone'),
      pickKey('Personal', 'v1', 'github'),
    ]);
    expect([...keptPicks(BOARD, picked)]).toEqual([pickKey('Personal', 'v1', 'ghe')]);
  });

  it('keys picks by account, vault and item, whatever characters they hold', () => {
    expect(pickKey('a', 'b,c', 'd')).not.toBe(pickKey('a,b', 'c', 'd'));
    expect(pickKey('a"', 'b', 'c')).not.toBe(pickKey('a', '"b', 'c'));
  });

  it('says why an Add failed: full, an item gone, a helper code, else the plain failure', () => {
    expect(addErrorText('onepassword-book-full')).toBe('The Password book holds up to 500 logins.');
    expect(addErrorText('not-found')).toBe('An item is no longer in 1Password. Nothing was added.');
    expect(addErrorText('link-off')).toBe(OP.linkOff);
    expect(addErrorText('timed-out')).toBe('1Password did not answer in time.');
    // A code with no line of its own says the Add failed, never that a list did.
    expect(addErrorText('failed')).toBe(BOOK.addFailed);
    expect(addErrorText('no-field')).toBe(BOOK.addFailed);
    expect(addErrorText('onepassword-unavailable')).toBe(BOOK.addFailed);
    expect(addErrorText(undefined)).toBe(BOOK.addFailed);
    expect(addErrorText('toString')).toBe(BOOK.addFailed);
  });

  it('closes only the panel that sent the Adds, and only when every Add landed', () => {
    const landed = book([login()]);
    const none = { show: null, toast: null, relist: false, close: false };
    expect(addEnd({ open: true, sameHost: true, last: landed, failed: null })).toEqual({
      ...none,
      show: landed,
      close: true,
    });
    // Closed while 1Password answered: the panel open now is a later one, and stays open.
    expect(addEnd({ open: false, sameHost: true, last: landed, failed: null })).toEqual({ ...none, show: landed });
    expect(addEnd({ open: true, sameHost: false, last: landed, failed: null })).toEqual(none);
    expect(addEnd({ open: true, sameHost: false, last: landed, failed: { reason: 'link-off' } })).toEqual(none);
  });

  it('after a failed Add, shows the last book that landed and reads the list again only while open', () => {
    const landed = book([login()]);
    const failed = { reason: 'timed-out' };
    expect(addEnd({ open: true, sameHost: true, last: landed, failed })).toEqual({
      show: landed,
      toast: '1Password did not answer in time.',
      relist: true,
      close: false,
    });
    expect(addEnd({ open: false, sameHost: true, last: landed, failed })).toMatchObject({
      relist: false,
      close: false,
    });
    expect(addEnd({ open: true, sameHost: true, last: null, failed: { reason: undefined } })).toEqual({
      show: null,
      toast: BOOK.addFailed,
      relist: false,
      close: false,
    });
  });

  it('keeps the board copy of the panel and page', () => {
    expect([BOOK.title, BOOK.description, BOOK.add]).toEqual([
      'Password book',
      'What Portato may ask 1Password for. Passwords stay in 1Password.',
      'Add from 1Password',
    ]);
    expect([BOOK.panelTitle, BOOK.search, BOOK.kindLogins, BOOK.kindKeys, BOOK.inBook, BOOK.panelNote]).toEqual([
      'Add from 1Password',
      'Search logins',
      'Logins',
      'API keys and tokens',
      'In the book',
      'This list holds titles, usernames and websites. No password leaves 1Password.',
    ]);
    expect(BOOK.footer).toBe(
      'Portato keeps vault and item IDs, so a rename in 1Password does not break a link. Remove an item here and Portato forgets it; 1Password keeps it.',
    );
    expect(BOOK.remove).toBe('Remove from book');
  });
});

const field = (change: Partial<OnePasswordHelperField> = {}): OnePasswordHelperField => ({
  id: 'credential',
  sectionId: null,
  title: 'credential',
  type: 'concealed',
  ...change,
});

describe('an API key row', () => {
  it('says the board label, the path in 1Password and the group of a key for web search', () => {
    expect(keyRowModel(key(), [savedHost()])).toEqual({
      label: 'Exa search key',
      server: null,
      line: 'Personal › Exa API › credential',
      group: 'Web search',
      name: 'Exa search key',
    });
    expect(
      ['deepseek', 'brave', 'firecrawl'].map(
        (provider) => keyRowModel(key({ use: { kind: 'provider', provider } as BookKey['use'] })).label,
      ),
    ).toEqual(['DeepSeek search key', 'Brave search key', 'Firecrawl key']);
    expect(keyPath(key({ field: '', fieldId: 'f9xx' }))).toBe('Personal › Exa API › f9xx');
  });

  it('keeps the board copy of the card and the remove question', () => {
    expect([BOOK.keys, BOOK.keysNote, BOOK.keyPanelNote]).toEqual([
      'API keys',
      'Only Portato reads these, never an agent',
      'This list holds titles and field names. Portato reads a key only when it uses it.',
    ]);
    expect(fill(BOOK.keyRemoveQuestion, { label: 'Exa search key' })).toBe(
      'Remove Exa search key from the Password book?',
    );
    expect(BOOK.keyRemoveNote).toBe('1Password keeps it. Portato stops using it for web search.');
  });

  it('finds the key a provider uses', () => {
    const exa = key();
    const brave = key({ id: 'pb_000000e2', use: { kind: 'provider', provider: 'brave' } });
    const state = book([], { keys: [exa, brave] });
    expect(providerKey(state, 'exa')).toBe(exa);
    expect(providerKey(state, 'brave')).toBe(brave);
    expect(providerKey(state, 'firecrawl')).toBeNull();
  });
});

describe('the API keys tab of the panel', () => {
  it('lists key items as buttons that stay open when the book links one of their fields', () => {
    const candidates: BookCandidates = {
      kind: 'keys',
      accounts: [
        {
          account: 'Personal',
          label: 'Personal',
          items: [candidate({ itemId: 'exa', title: 'Exa API', host: null, inBook: true })],
          error: null,
        },
      ],
    };
    const [group] = candidateRows(candidates, '');
    expect(group?.rows.map((row) => [row.title, row.disabled, row.note])).toEqual([['Exa API', false, BOOK.inBook]]);
  });

  it('offers each field with its kind, and picks the first concealed one', () => {
    const fields = [
      field({ id: 'user', title: 'username', type: 'text' }),
      field({ id: 'host', sectionId: 'details', title: '', type: 'url' }),
      field(),
    ];
    expect(keyFieldOptions(fields)).toEqual([
      { value: keyFieldValue(fields[0]!), title: 'username', note: 'Text', disabled: false },
      { value: keyFieldValue(fields[1]!), title: 'host', note: 'Address', disabled: false },
      { value: keyFieldValue(fields[2]!), title: 'credential', note: 'Concealed', disabled: false },
    ]);
    expect(defaultKeyField(fields)).toBe(keyFieldValue(fields[2]!));
    expect(defaultKeyField(fields.slice(0, 2))).toBe(keyFieldValue(fields[0]!));
    expect(defaultKeyField([])).toBe('');
    // A field id is unique only within its section.
    expect(keyFieldValue({ sectionId: null, id: 'a' })).not.toBe(keyFieldValue({ sectionId: 'a', id: 'a' }));
  });

  it('offers each web search provider, off with a note when another key from 1Password serves it', () => {
    const state = book([], { keys: [key({ use: { kind: 'provider', provider: 'brave' } })] });
    expect(keyUseOptions(state)).toEqual([
      { value: 'exa', title: 'Exa', note: '', disabled: false },
      { value: 'deepseek', title: 'DeepSeek', note: '', disabled: false },
      { value: 'brave', title: 'Brave', note: 'Has a key from 1Password', disabled: true },
      { value: 'firecrawl', title: 'Firecrawl', note: '', disabled: false },
    ]);
    expect(keyUseOptions(undefined).every((option) => !option.disabled)).toBe(true);
  });

  it('builds the Add only once an item, one of its fields and a use are picked', () => {
    const item = { account: 'Personal', vaultId: 'v1', itemId: 'exa' };
    const fields = [field(), field({ id: 'host', sectionId: 'details', type: 'url' })];
    expect(keyAddInput(item, fields, keyFieldValue(fields[1]!), 'brave')).toEqual({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'exa',
      sectionId: 'details',
      fieldId: 'host',
      use: { kind: 'provider', provider: 'brave' },
    });
    expect(keyAddInput(null, fields, keyFieldValue(fields[0]!), 'exa')).toBeNull();
    expect(keyAddInput(item, fields, '', 'exa')).toBeNull();
    expect(keyAddInput(item, fields, keyFieldValue({ sectionId: null, id: 'host' }), 'exa')).toBeNull();
    expect(keyAddInput(item, fields, keyFieldValue(fields[0]!), '')).toBeNull();
    expect(keyAddInput(item, fields, keyFieldValue(fields[0]!), 'duckduckgo')).toBeNull();
  });

  it('says why an Add of a key failed', () => {
    expect(keyAddErrorText('onepassword-key-in-use')).toBe(BOOK.keyInUse);
    expect(keyAddErrorText('onepassword-keys-full')).toBe(fill(BOOK.keysFull, { max: BOOK_KEYS_MAX }));
    expect(keyAddErrorText('not-found')).toBe(BOOK.keyNotFound);
    expect(keyAddErrorText('no-field')).toBe(BOOK.keyNoField);
    expect(keyAddErrorText('link-off')).toBe(candidateErrorText('link-off'));
    expect(keyAddErrorText('busy')).toBe('1Password is busy with another request.');
    expect(keyAddErrorText('failed')).toBe(BOOK.keyAddFailed);
    expect(keyAddErrorText(undefined)).toBe(BOOK.keyAddFailed);
    expect(keyAddErrorText('E_INTERNAL')).toBe(BOOK.keyAddFailed);
  });
});

describe('a linked key on the Web Search page', () => {
  it('says where the key lives in 1Password, or only that it comes from there', () => {
    const state = book([], {
      keys: [key(), key({ id: 'pb_000000e2', item: 'Firecrawl', use: { kind: 'provider', provider: 'firecrawl' } })],
    });
    const paths = linkedPaths(state);
    expect([...paths]).toEqual([
      ['exa', 'Personal › Exa API › credential'],
      ['firecrawl', 'Personal › Firecrawl › credential'],
    ]);
    expect(linkedKeyText(paths.get('exa') ?? null)).toBe('From 1Password: Personal › Exa API › credential');
    expect(linkedKeyText(null)).toBe('From 1Password');
    expect(PROVIDERS.linkedCheckFailed).toBe('1Password did not give the key.');
  });
});

function savedHost(change: Partial<SavedRemoteHost> = {}): SavedRemoteHost {
  return {
    hostId: 'mlx-serve-1',
    name: 'Lab server',
    kind: 'mlx-serve',
    host: '192.168.1.50',
    port: 8080,
    addresses: ['192.168.1.50'],
    baseUrl: 'http://192.168.1.50:8080',
    scope: 'inference',
    pqVerified: false,
    lastConnectedAt: null,
    addedAt: 1,
    tokenLink: null,
    ...change,
  };
}

describe("a server's bearer token in the book", () => {
  const remote = (hostId = 'mlx-serve-1'): BookKey =>
    key({
      id: 'pb_000000f1',
      item: 'Portato Remote',
      field: 'token',
      fieldId: 'token',
      use: { kind: 'remote', hostId },
    });

  it("shows the board's row: Remote bearer token, its place in 1Password, Remote", () => {
    expect(keyRowModel(remote())).toEqual({
      label: 'Remote bearer token',
      server: null,
      line: 'Personal › Portato Remote › token',
      group: 'Remote',
      name: 'Remote bearer token',
    });
  });

  it('names the server and where it is on the row and in the Remove question, so two servers of one name read apart', () => {
    const hosts = [
      savedHost({ hostId: 'mlx-serve-a', name: 'GPU box', host: '192.168.1.20', baseUrl: 'http://192.168.1.20:8080' }),
      savedHost({
        hostId: 'mlx-serve-b',
        name: 'GPU box',
        host: 'gpu.example.com',
        baseUrl: 'https://gpu.example.com/v1',
      }),
    ];
    const [home, cloud] = [keyRowModel(remote('mlx-serve-a'), hosts), keyRowModel(remote('mlx-serve-b'), hosts)];
    expect(home).toEqual({
      label: 'Remote bearer token',
      server: ' · GPU box',
      line: 'http://192.168.1.20:8080 · Personal › Portato Remote › token',
      group: 'Remote',
      name: 'Remote bearer token for GPU box (http://192.168.1.20:8080)',
    });
    expect(cloud.line).toBe('https://gpu.example.com/v1 · Personal › Portato Remote › token');
    expect(fill(BOOK.keyRemoveQuestion, { label: cloud.name })).toBe(
      'Remove Remote bearer token for GPU box (https://gpu.example.com/v1) from the Password book?',
    );
    expect(fill(BOOK.more, { title: home.name })).not.toBe(fill(BOOK.more, { title: cloud.name }));
    // A server no longer listed keeps the board's row.
    expect(keyRowModel(remote('gone'), hosts)).toEqual(keyRowModel(remote('gone')));
  });

  it('says on Remove what Portato stops: web search, or sending the token to the server', () => {
    const up = { mode: 'remote-engine', hostId: 'mlx-serve-1' } as const;
    expect(keyRemoveNote(key(), up)).toBe('1Password keeps it. Portato stops using it for web search.');
    expect(keyRemoveNote(remote(), null)).toBe('1Password keeps it. Portato stops sending it to the server.');
    for (const active of [
      { mode: 'local', hostId: null },
      { mode: 'remote-engine', hostId: 'mlx-serve-2' },
      { mode: 'remote-control', hostId: 'mlx-serve-1' },
    ] as const) {
      expect(keyRemoveNote(remote(), active)).toBe('1Password keeps it. Portato stops sending it to the server.');
    }
    expect(fill(BOOK.keyRemoveQuestion, { label: keyRowModel(remote()).label })).toBe(
      'Remove Remote bearer token from the Password book?',
    );
  });

  it('says on Remove that a connection up to that server keeps sending the token until it disconnects', () => {
    expect(keyRemoveNote(remote(), { mode: 'remote-engine', hostId: 'mlx-serve-1' })).toBe(
      '1Password keeps it. The connection that is up keeps sending it to the server until you disconnect.',
    );
  });

  it('finds the key a server uses, apart from the providers', () => {
    const server = remote();
    const state = book([], { keys: [key(), server] });
    expect(remoteKey(state, 'mlx-serve-1')).toBe(server);
    expect(remoteKey(state, 'mlx-serve-2')).toBeNull();
    expect(providerKey(state, 'exa')).toBe(state.keys[0]);
    expect(linkedPaths(state).size).toBe(1);
  });

  it('offers the saved mlx serve servers by name after the providers, each off when a key serves it', () => {
    const hosts = [
      savedHost(),
      savedHost({ hostId: 'studio', name: 'Mac Studio', kind: 'portato', baseUrl: undefined }),
      savedHost({ hostId: 'mlx-serve-2', name: 'Rack' }),
    ];
    const state = book([], { keys: [remote('mlx-serve-2')] });
    expect(keyUseOptions(state, hosts).slice(4)).toEqual([
      {
        value: hostUseValue('mlx-serve-1'),
        title: 'Lab server',
        note: 'http://192.168.1.50:8080 · mlx serve',
        disabled: false,
      },
      {
        value: hostUseValue('mlx-serve-2'),
        title: 'Rack',
        note: 'http://192.168.1.50:8080 · Has a key from 1Password',
        disabled: true,
      },
    ]);
    expect(keyUseOptions(state).map((option) => option.value)).toEqual(['exa', 'deepseek', 'brave', 'firecrawl']);
    // No server value can be a provider's.
    expect(keyUseOptions(undefined, hosts).filter((option) => option.value === 'exa')).toHaveLength(1);
  });

  it('offers two servers of one name apart, each with where its token goes, as Settings, Remote shows it', () => {
    const hosts = [
      savedHost({ hostId: 'mlx-serve-a', name: 'GPU box', host: '192.168.1.20', baseUrl: 'http://192.168.1.20:8080' }),
      savedHost({
        hostId: 'mlx-serve-b',
        name: 'GPU box',
        host: 'gpu.example.com',
        baseUrl: 'https://gpu.example.com/v1',
      }),
      savedHost({ hostId: 'mlx-serve-c', name: 'GPU box', host: 'fe80::1', port: 9000, baseUrl: undefined }),
    ];
    const servers = keyUseOptions(book([], { keys: [] }), hosts).slice(4);
    const shown = servers.map((option) => `${option.title} ${option.note}`);
    expect(new Set(shown).size).toBe(3);
    expect(servers.map((option) => option.note)).toEqual([
      'http://192.168.1.20:8080 · mlx serve',
      'https://gpu.example.com/v1 · mlx serve',
      '[fe80::1]:9000 · mlx serve',
    ]);
    expect(serverEndpoint(hosts[2]!)).toBe('[fe80::1]:9000');
  });

  it('builds the Add of a server key only for a saved mlx serve server still listed', () => {
    const item = { account: 'Personal', vaultId: 'v1', itemId: 'remote' };
    const fields = [field({ id: 'token', title: 'token' })];
    const hosts = [savedHost(), savedHost({ hostId: 'studio', kind: 'portato' })];
    expect(keyAddInput(item, fields, keyFieldValue(fields[0]!), hostUseValue('mlx-serve-1'), hosts)).toEqual({
      account: 'Personal',
      vaultId: 'v1',
      itemId: 'remote',
      sectionId: null,
      fieldId: 'token',
      use: { kind: 'remote', hostId: 'mlx-serve-1' },
    });
    expect(keyAddInput(item, fields, keyFieldValue(fields[0]!), hostUseValue('gone'), hosts)).toBeNull();
    expect(keyAddInput(item, fields, keyFieldValue(fields[0]!), hostUseValue('studio'), hosts)).toBeNull();
    expect(keyAddInput(item, fields, keyFieldValue(fields[0]!), hostUseValue('mlx-serve-1'))).toBeNull();
    expect(keyAddInput(item, fields, keyFieldValue(fields[0]!), 'mlx-serve-1', hosts)).toBeNull();
  });

  it('says when the server is no longer saved, from the reason the book answers', () => {
    expect(keyAddErrorText(KEY_HOST_GONE)).toBe('That server is no longer saved. Nothing was added.');
    expect(keyAddErrorText('onepassword-link-failed')).toBe(BOOK.keyAddFailed);
  });

  it('marks a server whose token comes from 1Password on Settings, Remote', () => {
    expect(hostTokenNote(savedHost())).toBeNull();
    expect(
      hostTokenNote(
        savedHost({
          tokenLink: { account: 'Personal', vaultId: 'v1', itemId: 'remote', sectionId: null, fieldId: 'token' },
        }),
      ),
    ).toBe('From 1Password');
  });
});
