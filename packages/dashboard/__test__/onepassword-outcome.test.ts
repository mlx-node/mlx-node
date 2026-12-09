/**
 * What a helper reply means for the 1Password row (`src/onepassword/outcome.ts`), and the reply check
 * (`readHelperReply`): the three typed SDK errors, the codes, the text table, unknown text shown as it is, and every
 * reply kind read with exactly its keys, none that carries a login value.
 */

import { describe, expect, it } from 'vite-plus/test';

import {
  cleanMessage,
  CODE_NO_ANSWER,
  ipcFailureCode,
  MESSAGE_MAX,
  replyOutcome,
  SDK_TEXT_STATES,
  sdkTextState,
} from '../src/onepassword/outcome.js';
import {
  BOOK_USERNAMES_MAX,
  HELPER_USERNAME_MAX,
  readConnectReply,
  readHelperReply,
  type OnePasswordHelperCode,
  type OnePasswordHelperReply,
} from '../src/onepassword/types.js';

describe('replyOutcome', () => {
  it('maps ok to allowed and the two expiry classes to asks on next use', () => {
    expect(replyOutcome({ kind: 'ok' })).toEqual({ state: 'allowed', message: null });
    for (const name of ['DesktopSessionExpired', 'AuthExpired'] as const) {
      expect(replyOutcome({ kind: 'sdk-error', name, message: 'whatever' })).toEqual({
        state: 'expired',
        message: null,
      });
    }
  });

  it('shows a rate limit and any unknown text as no answer, with the SDK words', () => {
    expect(replyOutcome({ kind: 'sdk-error', name: 'RateLimitExceeded', message: 'rate limit exceeded' })).toEqual({
      state: 'no-answer',
      message: 'rate limit exceeded',
    });
    expect(replyOutcome({ kind: 'sdk-error', name: null, message: 'something new\nhappened' })).toEqual({
      state: 'no-answer',
      message: 'something new happened',
    });
    expect(replyOutcome({ kind: 'sdk-error', name: null, message: '   ' })).toEqual({
      state: 'no-answer',
      message: null,
    });
  });

  it('shows a stopped helper as no answer with its words', () => {
    expect(replyOutcome({ kind: 'stopped', message: 'The 1Password helper stopped.' })).toEqual({
      state: 'no-answer',
      message: 'The 1Password helper stopped.',
    });
  });

  it('reads expired and link off codes as their states, and every other code as no answer with fixed words', () => {
    expect(replyOutcome({ kind: 'code', code: 'expired' })).toEqual({ state: 'expired', message: null });
    expect(replyOutcome({ kind: 'code', code: 'link-off' })).toEqual({ state: 'link-off', message: null });
    const others: OnePasswordHelperCode[] = ['busy', 'timed-out', 'failed', 'channel', 'rate-limited', 'refused'];
    for (const code of others) {
      expect(replyOutcome({ kind: 'code', code })).toEqual({ state: 'no-answer', message: CODE_NO_ANSWER });
    }
    expect(CODE_NO_ANSWER).toBe('1Password did not answer.');
  });

  it('reads the two SDK texts it knows as the app states, keeping the words', () => {
    expect(
      replyOutcome({ kind: 'sdk-error', name: null, message: 'Error: 1Password desktop application not found' }),
    ).toEqual({ state: 'app-not-found', message: 'Error: 1Password desktop application not found' });
    expect(
      replyOutcome({
        kind: 'sdk-error',
        name: null,
        message: 'Failed to initialize native library: sendMessage function not found on module.',
      }),
    ).toEqual({
      state: 'app-too-old',
      message: 'Failed to initialize native library: sendMessage function not found on module.',
    });
  });
});

describe('the text table', () => {
  it('has one row per text state, the unknown ones still empty', () => {
    expect(SDK_TEXT_STATES.map((row) => row.state)).toEqual([
      'app-not-found',
      'app-too-old',
      'link-off',
      'wrong-name',
      'denied',
      'no-answer',
    ]);
    for (const row of SDK_TEXT_STATES.slice(2)) expect(row.words).toEqual([]);
  });

  it('matches case-blind anywhere, and knows nothing else', () => {
    expect(sdkTextState('1PASSWORD DESKTOP APPLICATION NOT FOUND')).toBe('app-not-found');
    expect(sdkTextState('account not found')).toBeNull();
    expect(sdkTextState('')).toBeNull();
  });
});

describe('IPC failure codes', () => {
  it('reads the whole code after the prefix', () => {
    expect(ipcFailureCode('IPC operation failed: -3')).toBe(-3);
    expect(ipcFailureCode('ipc operation failed:-31 later')).toBe(-31);
    expect(ipcFailureCode('IPC operation failed: 7')).toBe(7);
    expect(ipcFailureCode('IPC operation failed: x')).toBeNull();
    expect(ipcFailureCode('operation failed: -3')).toBeNull();
  });

  it('maps no SDK endpoint (macOS -3, Linux and Windows -2) to link off, and no other code', () => {
    expect(sdkTextState('IPC operation failed: -3')).toBe('link-off');
    expect(sdkTextState('IPC operation failed: -2')).toBe('link-off');
    expect(sdkTextState('IPC operation failed: -31')).toBeNull();
    expect(sdkTextState('IPC operation failed: -4')).toBeNull();
    expect(replyOutcome({ kind: 'sdk-error', name: null, message: 'IPC operation failed: -3' })).toEqual({
      state: 'link-off',
      message: null,
    });
  });
});

describe('cleanMessage', () => {
  it('turns control characters into spaces and cuts long text', () => {
    expect(cleanMessage('\u0000a\tb\u007f ')).toBe('a b');
    expect(cleanMessage('x'.repeat(MESSAGE_MAX + 50))).toHaveLength(MESSAGE_MAX);
  });
});

const ITEM_INFO = {
  vaultId: 'v1',
  itemId: 'i1',
  title: 'GitHub',
  category: 'login',
  websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
  username: 'octo',
  methods: { password: true, otp: false },
  fields: [],
} as const;

const KEY_INFO = {
  ...ITEM_INFO,
  category: 'api',
  username: null,
  websites: [],
  fields: [
    { id: 'credential', sectionId: null, title: 'credential', type: 'concealed' },
    { id: 'host', sectionId: 's1', title: 'host', type: 'url' },
  ],
} as const;

describe('readHelperReply', () => {
  it('accepts the metadata kinds and codes with exactly their keys', () => {
    const good: OnePasswordHelperReply[] = [
      { kind: 'code', code: 'not-found' },
      { kind: 'vaults', vaults: [{ id: 'v1', title: 'Personal', personal: true }] },
      { kind: 'vaults', vaults: [] },
      {
        kind: 'items',
        items: [
          {
            vaultId: 'v1',
            vault: 'Personal',
            itemId: 'i1',
            title: 'GitHub',
            category: 'login',
            websites: [{ url: 'https://github.com', autofill: 'exact' }],
            username: null,
          },
          {
            vaultId: 'v1',
            vault: 'Personal',
            itemId: 'i3',
            title: 'Exa',
            category: 'api',
            websites: [],
            username: null,
          },
        ],
      },
      { kind: 'items', items: [] },
      {
        kind: 'usernames',
        usernames: [
          { vaultId: 'v1', itemId: 'i1', username: 'octo@example.com' },
          { vaultId: 'v1', itemId: 'i2', username: 'u'.repeat(HELPER_USERNAME_MAX) },
          { vaultId: 'v2', itemId: 'i3', username: null },
        ],
      },
      { kind: 'usernames', usernames: [] },
      { kind: 'item', item: { ...ITEM_INFO, websites: [...ITEM_INFO.websites], fields: [] } },
      { kind: 'item', item: { ...KEY_INFO, websites: [], fields: KEY_INFO.fields.map((field) => ({ ...field })) } },
    ];
    for (const reply of good) expect(readHelperReply(structuredClone(reply))).toEqual(reply);
  });

  it('refuses a kind that carries a login value', () => {
    expect(readHelperReply({ kind: 'login-secret', username: 'octo', password: 'S3CRET' })).toBeNull();
    expect(readHelperReply({ kind: 'login-secret', username: null, password: 'S3CRET' })).toBeNull();
    expect(readHelperReply({ kind: 'code-secret', code: '123456' })).toBeNull();
    expect(readHelperReply({ kind: 'key-secret', value: 'S3CRET' })).toBeNull();
  });

  it('refuses a metadata reply with a key too many or too few, or one bad element', () => {
    for (const value of [
      { kind: 'code', code: 'nope' },
      { kind: 'code', code: 'failed', message: 'SDK words' },
      { kind: 'vaults' },
      { kind: 'vaults', vaults: [{ id: 'v1', title: 'P' }] },
      { kind: 'vaults', vaults: [{ id: 'v1', title: 'P', personal: 'yes' }] },
      {
        kind: 'items',
        items: [{ vaultId: 'v1', itemId: 'i1', title: 'T', category: 'login', websites: [], username: null }],
      },
      {
        kind: 'items',
        items: [{ vaultId: 'v1', vault: 'P', itemId: 'i1', title: 'T', category: 'login', websites: [] }],
      },
      {
        kind: 'items',
        items: [
          { vaultId: 'v1', vault: 'P', itemId: 'i1', title: 'T', category: 'card', websites: [], username: null },
        ],
      },
      {
        kind: 'items',
        items: [
          {
            vaultId: 'v1',
            vault: 'P',
            itemId: 'i1',
            title: 'T',
            category: 'login',
            websites: [{ url: 'https://a.test', autofill: 'sometimes' }],
            username: null,
          },
        ],
      },
      { kind: 'item', item: { ...ITEM_INFO, password: 'S3CRET' } },
      { kind: 'item', item: { ...ITEM_INFO, methods: { password: true } } },
      { kind: 'item', item: { ...ITEM_INFO, fields: [{ id: 'f', sectionId: null, title: 't', type: 'totp' }] } },
      {
        kind: 'item',
        item: { ...ITEM_INFO, fields: [{ id: 'f', sectionId: null, title: 't', type: 'text', value: 'S3CRET' }] },
      },
      { kind: 'item', item: { ...ITEM_INFO, username: 7 } },
      { kind: 'item', item: ITEM_INFO, extra: 1 },
    ]) {
      expect(readHelperReply(value)).toBeNull();
    }
  });

  it('refuses a listed login with any username but null, and a list with a key more: a list reads no username', () => {
    const listed = (username: unknown) => ({
      kind: 'items',
      items: [
        { vaultId: 'v1', vault: 'P', itemId: 'ok', title: 'T', category: 'login', websites: [], username: null },
        { vaultId: 'v1', vault: 'P', itemId: 'i1', title: 'T', category: 'login', websites: [], username },
      ],
    });
    expect(readHelperReply(listed(null))).not.toBeNull();
    for (const username of ['octo', 7, true, {}, ['octo'], '', undefined]) {
      expect(readHelperReply(listed(username))).toBeNull();
    }
    expect(readHelperReply({ kind: 'items', items: [], usernames: 'all' })).toBeNull();
  });

  it('refuses a usernames reply with a username that is not text, empty or too long, or any other shape', () => {
    const read = (username: unknown) => ({
      kind: 'usernames',
      usernames: [
        { vaultId: 'v1', itemId: 'ok', username: 'octo' },
        { vaultId: 'v1', itemId: 'i1', username },
      ],
    });
    expect(readHelperReply(read(null))).not.toBeNull();
    for (const username of [7, true, {}, ['octo'], '', 'u'.repeat(HELPER_USERNAME_MAX + 1), undefined]) {
      expect(readHelperReply(read(username))).toBeNull();
    }
    const most = Array.from({ length: BOOK_USERNAMES_MAX }, (_, i) => ({
      vaultId: 'v1',
      itemId: `i${i}`,
      username: null,
    }));
    expect(readHelperReply({ kind: 'usernames', usernames: most })).not.toBeNull();
    for (const value of [
      { kind: 'usernames' },
      { kind: 'usernames', usernames: null },
      { kind: 'usernames', usernames: [], extra: 1 },
      { kind: 'usernames', usernames: [...most, { vaultId: 'v1', itemId: 'x', username: null }] },
      { kind: 'usernames', usernames: [{ vaultId: 'v1', itemId: 'i1' }] },
      { kind: 'usernames', usernames: [{ vaultId: 'v1', itemId: 'i1', username: 'octo', password: 'S3CRET' }] },
      { kind: 'usernames', usernames: [{ vaultId: 7, itemId: 'i1', username: 'octo' }] },
      { kind: 'usernames', usernames: ['octo'] },
    ]) {
      expect(readHelperReply(value)).toBeNull();
    }
  });

  it('reads a Connect reply only of the kinds a Connect can get', () => {
    expect(readConnectReply({ kind: 'code', code: 'busy' })).toEqual({ kind: 'code', code: 'busy' });
    expect(readConnectReply({ kind: 'ok' })).toEqual({ kind: 'ok' });
    expect(readConnectReply({ kind: 'vaults', vaults: [] })).toBeNull();
    expect(readConnectReply({ kind: 'item', item: ITEM_INFO })).toBeNull();
  });

  it('accepts the three shapes with exactly their keys', () => {
    expect(readHelperReply({ kind: 'ok' })).toEqual({ kind: 'ok' });
    expect(readHelperReply({ kind: 'stopped', message: 'gone' })).toEqual({ kind: 'stopped', message: 'gone' });
    expect(readHelperReply({ kind: 'sdk-error', name: null, message: 'm' })).toEqual({
      kind: 'sdk-error',
      name: null,
      message: 'm',
    });
    expect(readHelperReply({ kind: 'sdk-error', name: 'AuthExpired', message: 'm' })).toEqual({
      kind: 'sdk-error',
      name: 'AuthExpired',
      message: 'm',
    });
  });

  it('refuses any other shape', () => {
    for (const value of [
      null,
      [],
      'ok',
      { kind: 'ok', extra: 1 },
      { kind: 'stopped' },
      { kind: 'sdk-error', name: 'Other', message: 'm' },
      { kind: 'sdk-error', message: 'm' },
      { kind: 'value', value: 'x' },
    ]) {
      expect(readHelperReply(value)).toBeNull();
    }
  });
});
