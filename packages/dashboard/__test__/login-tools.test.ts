/**
 * The page's reading of the agent's sign-in: both call shapes, the server's own result lines (written by
 * `result-text.ts`, read back here), the thread line of each call with the code step joined to its fill, and the
 * card's words.
 */

import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import { LOGINS_TOOL_KEYS } from '../src/chat/agent/profiles.js';
import type { LoginReason as ServerReason } from '../src/chat/logins/broker-wire.js';
import { formatFailureText, formatFillText, formatListText } from '../src/chat/logins/result-text.js';
import type { FilledPart } from '../src/onepassword/peek-types.js';
import { CHAT, fill } from '../ui/src/lib/chat-strings.js';
import type { LoginInteraction } from '../ui/src/lib/chat-types.js';
import {
  FILL_LOGIN_TOOL,
  LIST_LOGINS_TOOL,
  loginAnswerPath,
  loginCardModel,
  loginPartsText,
  loginThread,
  parseLoginCall,
  parseLoginResult,
  type LoginFilledPart,
  type LoginReason,
} from '../ui/src/lib/login-tools.js';
import type { TranscriptEntry } from '../ui/src/lib/types.js';

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

const L = CHAT.login;
const ID = 'pb_0000c10d';

function tool(over: Partial<ToolEntry> & Pick<ToolEntry, 'id' | 'name' | 'input'>): ToolEntry {
  return { kind: 'tool', ts: 1_000, title: over.name, status: 'completed', ...over };
}

function fillCall(id: string, output: string | undefined, ts: number, endTs: number, status = 'completed'): ToolEntry {
  return tool({
    id: `t${ts}`,
    name: 'use_tool',
    input: JSON.stringify({ variant: 'UseTool', tool_name: FILL_LOGIN_TOOL, tool_input: { id, reason: 'invoice' } }),
    output,
    ts,
    endTs,
    status,
  });
}

describe('the sign-in calls', () => {
  it('reads both shapes and nothing else', () => {
    const direct = JSON.stringify({ site: 'console.example.com' });
    expect(parseLoginCall(LIST_LOGINS_TOOL, direct)).toEqual({ kind: 'list', site: 'console.example.com' });
    expect(
      parseLoginCall(
        FILL_LOGIN_TOOL,
        JSON.stringify({ variant: 'MCPTool', tool_name: FILL_LOGIN_TOOL, tool_input: { id: ID } }),
      ),
    ).toEqual({ kind: 'fill', id: ID });
    expect(
      parseLoginCall(
        'use_tool',
        JSON.stringify({ tool_name: FILL_LOGIN_TOOL, tool_input: JSON.stringify({ id: ID }) }),
      ),
    ).toEqual({ kind: 'fill', id: ID });
    expect(parseLoginCall('use_tool', JSON.stringify({ tool_name: 'mlx_gmail__gmail_search', tool_input: {} }))).toBe(
      null,
    );
    expect(parseLoginCall(FILL_LOGIN_TOOL, JSON.stringify({ variant: 'MCPTool', tool_name: LIST_LOGINS_TOOL }))).toBe(
      null,
    );
    expect(parseLoginCall(FILL_LOGIN_TOOL, '{"id": ""}')).toBe(null);
    expect(parseLoginCall(LIST_LOGINS_TOOL, 'not json')).toBe(null);
  });

  it("reads the server's own result lines", () => {
    const list = { kind: 'list', site: 'console.example.com' } as const;
    const one = { kind: 'fill', id: ID } as const;
    expect(
      parseLoginResult(list, formatListText([{ id: ID, title: 'Example Cloud', username: 'alex@example.com' }])),
    ).toEqual({ kind: 'list', count: 1 });
    expect(parseLoginResult(list, formatListText({ ok: false, reason: 'agents_off' }))).toEqual({
      kind: 'failed',
      reason: 'agents_off',
    });
    const filled = formatFillText({
      ok: true,
      filled: ['username', 'password'],
      site: 'console.example.com',
      title: 'Example Cloud',
    });
    expect(parseLoginResult(one, filled)).toEqual({
      kind: 'filled',
      filled: ['username', 'password'],
      site: 'console.example.com',
      title: 'Example Cloud',
    });
    expect(parseLoginResult(one, formatFailureText('denied'))).toEqual({ kind: 'failed', reason: 'denied' });
    // A result with any other key, an unknown part or reason, or a list for a fill does not read.
    expect(parseLoginResult(one, '{"ok":true,"filled":["password"],"site":"a","title":"b","value":"x"}')).toBe(null);
    expect(parseLoginResult(one, '{"ok":true,"filled":["pin"],"site":"a","title":"b"}')).toBe(null);
    expect(parseLoginResult(one, '{"ok":false,"reason":"nope"}')).toBe(null);
    expect(parseLoginResult(one, '[]')).toBe(null);
  });

  it('copies the server tool names and filled parts exactly', () => {
    expect([LIST_LOGINS_TOOL, FILL_LOGIN_TOOL]).toEqual([...LOGINS_TOOL_KEYS]);
    expectTypeOf<LoginFilledPart>().toEqualTypeOf<FilledPart>();
  });

  it('copies the server reasons exactly, each with words', () => {
    expectTypeOf<LoginReason>().toEqualTypeOf<ServerReason>();
    for (const reason of Object.keys(L.reasons) as LoginReason[]) {
      expect(parseLoginResult({ kind: 'fill', id: ID }, formatFailureText(reason))).toEqual({ kind: 'failed', reason });
      expect(L.reasons[reason].length).toBeGreaterThan(0);
    }
  });
});

describe('the thread lines', () => {
  const signedIn = formatFillText({
    ok: true,
    filled: ['username', 'password'],
    site: 'console.example.com',
    title: 'Example Cloud',
  });
  const code = formatFillText({
    ok: true,
    filled: ['one-time code'],
    site: 'console.example.com',
    title: 'Example Cloud',
  });

  it('a list says what the book had; a running call says what it waits on', () => {
    const entries: TranscriptEntry[] = [0, 1, 3].map((n) =>
      tool({
        id: `l${n}`,
        name: LIST_LOGINS_TOOL,
        input: JSON.stringify({ site: 'example.com' }),
        output: formatListText(
          Array.from({ length: n }, (_, k) => ({ id: `pb_0000000${k}`, title: 'T', username: null })),
        ),
      }),
    );
    entries.push(
      tool({ id: 'l9', name: LIST_LOGINS_TOOL, input: '{"site":"example.com"}', status: 'in_progress' }),
      fillCall(ID, undefined, 5_000, 5_000, 'in_progress'),
    );
    const { lines } = loginThread(entries);
    expect([...lines.values()]).toEqual([
      { kind: 'list', text: fill(L.foundNone, { site: 'example.com' }), status: 'done' },
      { kind: 'list', text: fill(L.foundOne, { site: 'example.com' }), status: 'done' },
      { kind: 'list', text: fill(L.found, { n: 3, site: 'example.com' }), status: 'done' },
      { kind: 'list', text: fill(L.looking, { site: 'example.com' }), status: 'running' },
      { kind: 'fill', text: L.asking, status: 'running' },
    ]);
  });

  it('the code step of the same login joins its fill with the seconds between them', () => {
    const first = fillCall(ID, signedIn, 1_000, 9_000);
    const later = fillCall(ID, code, 20_000, 23_400);
    const { lines, merged } = loginThread([first, later]);
    expect(lines.get(first)).toEqual({
      kind: 'fill',
      text: `${fill(L.signedIn, { site: 'console.example.com', title: 'Example Cloud' })}${fill(L.codeLater, { s: 14 })}`,
      status: 'done',
    });
    expect(merged).toEqual(new Set([later]));
  });

  it("a code with no fill before it, or another login's, has its own line; a refusal says why", () => {
    const other = fillCall('pb_0000beef', signedIn, 1_000, 2_000);
    const alone = fillCall(ID, code, 3_000, 4_000);
    const denied = fillCall(ID, formatFailureText('denied'), 5_000, 6_000);
    const failed = fillCall(ID, formatFailureText('page_changed'), 7_000, 8_000);
    const odd = fillCall(ID, 'Tool call failed', 9_000, 9_500, 'failed');
    const { lines, merged } = loginThread([other, alone, denied, failed, odd]);
    expect(merged.size).toBe(0);
    expect(lines.get(alone)).toEqual({
      kind: 'fill',
      text: fill(L.codeFilled, { site: 'console.example.com', title: 'Example Cloud' }),
      status: 'done',
    });
    expect(lines.get(denied)).toEqual({ kind: 'fill', text: L.denied, status: 'failed' });
    expect(lines.get(failed)).toEqual({
      kind: 'fill',
      text: fill(L.failed, { reason: L.reasons.page_changed }),
      status: 'failed',
    });
    expect(lines.get(odd)).toEqual({
      kind: 'fill',
      text: fill(L.failed, { reason: L.reasons.unavailable }),
      status: 'failed',
    });
  });
});

describe('the card', () => {
  const card: LoginInteraction = {
    id: 'iid-1',
    kind: 'login',
    toolCallId: 'login-ask:iid-1',
    openedAt: 1,
    site: 'console.example.com',
    tab: 'Example Cloud',
    quote: 'I need the November invoice.',
    crossSite: null,
    title: 'example Cloud',
    username: 'alex@example.com',
    vault: 'Personal',
    methods: ['password', 'otp'],
  };

  it('names the site, the tab, the reason and the login', () => {
    expect(loginCardModel(card)).toEqual({
      title: 'Sign in to console.example.com?',
      meta: 'Peek · Example Cloud tab',
      quote: '"I need the November invoice."',
      crossSite: null,
      letter: 'E',
      itemTitle: 'example Cloud',
      itemLine: 'alex@example.com · Personal',
      parts: 'Email, password, one-time code',
      note: L.note,
      remote: null,
    });
    const bare = loginCardModel({
      ...card,
      tab: null,
      quote: null,
      crossSite: 'shop.example.net',
      username: null,
      methods: ['password'],
    });
    expect(bare).toMatchObject({
      meta: 'Peek',
      quote: null,
      crossSite: fill(L.crossSite, { site: 'console.example.com', main: 'shop.example.net' }),
      itemLine: 'Personal',
      parts: 'Password',
    });
  });

  it('a window that controls another computer says where to answer', () => {
    expect(loginCardModel(card, 'Studio').remote).toBe('Answer this on Studio.');
    expect(loginCardModel(card, null).remote).toBe(fill(L.remote, { device: L.remoteDevice }));
  });

  it('names a plain username a username', () => {
    expect(loginPartsText('sam', ['password'])).toBe('Username, password');
    expect(loginPartsText(null, ['otp'])).toBe('One-time code');
  });

  it('posts the answer to the asks route of the conversation and card', () => {
    expect(loginAnswerPath('c 1', 'i/1')).toBe('/onepassword/asks/c%201/i%2F1');
  });
});
