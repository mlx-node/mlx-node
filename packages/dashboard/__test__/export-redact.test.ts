/** Export for debug: what the rules find in a text, and how a file is redacted with the user's choices. */

import { describe, expect, it } from 'vite-plus/test';

import { isSecretName, ruleSpans, type RuleNames } from '../src/export/detect.js';
import { FindingTable, redactPieces, type RedactContext } from '../src/export/findings.js';
import { maskValue } from '../src/export/mask.js';
import { checkParts, CHECK_SYSTEM, parseAgentCheck, readCheckAnswer } from '../src/export/model-check-text.js';
import { PictureBox, processFile, type SnapFile } from '../src/export/process.js';

const NAMES: RuleNames = { homes: ['/Users/bob'], user: 'bob', hosts: ['Bobs-Mac.local', 'Bobs-Mac'] };
const KEY = 'sk-test-LEAKCANARY-0123456789abcdef';

function kinds(text: string): Array<[string, string]> {
  return ruleSpans(text, NAMES, { shapes: true })
    .sort((a, b) => a.start - b.start)
    .map((s) => [s.kind, s.value]);
}

function ctx(redacted: RedactContext['redacted'], extras: RedactContext['extras'] = []): RedactContext {
  return {
    needles: [KEY],
    names: NAMES,
    extras,
    table: new FindingTable(),
    redacted,
    counts: new Map(),
    known: new Set<string>(),
  };
}

const ALL = (): boolean => true;

describe('export rules', () => {
  it('finds token shapes, secret fields, emails, url credentials, home, user, host and private paths', () => {
    expect(kinds('token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ok')).toEqual([
      ['token', 'ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'],
    ]);
    expect(kinds('Authorization: Bearer abc123def')).toEqual([['token', 'abc123def']]);
    expect(kinds('url a=1&password=hunter22&b=2')).toEqual([['secret_field', 'hunter22']]);
    expect(kinds('{"api_key": "k-998877"}')).toEqual([['secret_field', 'k-998877']]);
    expect(kinds('mail ann.lee+x@example.co.uk, now')).toEqual([['email', 'ann.lee+x@example.co.uk']]);
    expect(kinds('git https://ann:pw1@github.com/x.git')).toEqual([['url_credentials', 'ann:pw1']]);
    expect(kinds('cd /Users/bob/proj on Bobs-Mac.local as bob')).toEqual([
      ['home', '/Users/bob'],
      ['user', 'bob'],
      ['host', 'Bobs-Mac.local'],
      ['user', 'bob'],
    ]);
    expect(kinds('open /Volumes/Client X/a and /Users/ann/b')).toEqual([
      ['path', '/Volumes/Client'],
      ['path', '/Users/ann/b'],
    ]);
  });

  it('leaves plain words, model names, ids, versions, system and API paths', () => {
    for (const plain of [
      'Qwen3-Coder-30B-A3B-Instruct-4bit at 262144 tokens',
      'call hf_hub_download and npm_config_cache',
      'session 01a20000-0000-7000-8000-00000000000a',
      'install react@19.2.0 and @types/node',
      'ran /usr/bin/git in /tmp/x and GET /api/sessions/x',
      '"max_tokens": 100, "token": true, "password": "${PASSWORD}"',
      'see /Users/Shared/notes',
    ]) {
      expect(kinds(plain)).toEqual([]);
    }
    expect(isSecretName('"client_secret"')).toBe(true);
    expect(isSecretName('modelKey')).toBe(false);
  });

  it('takes no UUID for a token, and no %XX escape into one', () => {
    expect(kinds('session 01b30000-0000-7000-8000-000000000001 and 7f7b9b8b-4d6f-4c55-be03-b19c1ad3a01e')).toEqual([]);
    // The escape is cut off: the folder name alone is the run, as in the plain path.
    expect(kinds('dir %2Fvar%2Ffolders%2Fn9%2Fkr1m2n3b4v5c6x7z8a9s0d1f2gn%2FT')).toEqual([
      ['token', 'kr1m2n3b4v5c6x7z8a9s0d1f2gn'],
    ]);
    expect(kinds('dir /var/folders/n9/kr1m2n3b4v5c6x7z8a9s0d1f2gn/T')).toEqual([
      ['token', 'kr1m2n3b4v5c6x7z8a9s0d1f2gn'],
    ]);
  });

  it('never takes one of the session ids for a token; a real token beside it still counts', () => {
    const id = 'toolu_5feceb66ffc86f38d952786c6d696c79';
    const c = { ...ctx(null), known: new Set([id]) };
    redactPieces(
      [`log terminal/${id}.log then Bearer ghp_R3alLook1ngT0kenAAAA1111bbbb2222cccc`],
      c,
      { where: 'x', group: 'terminal' },
      true,
      false,
    );
    expect(c.table.list().map((f) => [f.kind, f.value])).toEqual([
      ['token', 'ghp_R3alLook1ngT0kenAAAA1111bbbb2222cccc'],
    ]);
  });

  it('builds the previews of 16,000 distinct paths in one record quickly', () => {
    const text = Array.from({ length: 16_000 }, (_, i) => `/Volumes/data/p${i}/f.txt`).join(' ');
    const c = ctx(null);
    const started = performance.now();
    redactPieces([text], c, { where: 'Message 1', group: 'conversation' }, true, false);
    // Was 6 s before the spans were indexed once per text.
    expect(performance.now() - started).toBeLessThan(2_000);
    const list = c.table.list();
    expect(list).toHaveLength(16_000);
    expect(list[0]!.preview).toContain('\u0001');
    expect(list.at(-1)!.preview).toBe('');
  });

  it('a user path that is not the home is a path', () => {
    expect(kinds('see /Users/bobby/x')).toEqual([['path', '/Users/bobby/x']]);
  });
});

describe('export redaction', () => {
  it("replaces the app's secrets always, and each finding with one placeholder everywhere", () => {
    const c = ctx(ALL);
    const one = redactPieces(
      [`key ${KEY} mail ann@example.com`],
      c,
      { where: 'a', group: 'conversation' },
      true,
      false,
    );
    const two = redactPieces([`again ann@example.com and ${KEY}`], c, { where: 'b', group: 'agent' }, true, false);
    expect(one.join('')).toBe('key [secret_1] mail [email_1]');
    expect(two.join('')).toBe('again [email_1] and [secret_1]');
    expect(c.counts.get('secret')).toBe(2);
    expect(c.table.get('email', 'ann@example.com')?.groups).toEqual(new Set(['conversation', 'agent']));
  });

  it('keeps a finding the user keeps, never a secret the app holds', () => {
    const c = ctx((f) => f.kind !== 'email');
    const out = redactPieces([`${KEY} ann@example.com`], c, { where: 'a', group: 'g' }, true, false);
    expect(out.join('')).toBe('[secret_1] ann@example.com');
  });

  it('finds a key split across streamed chunks and cuts it from both', () => {
    const c = ctx(ALL);
    const pieces = ['here: sk-test-LEAK', 'CANARY-0123456789abcdef', ' done'];
    const out = redactPieces(pieces, c, { where: 'a', group: 'g' }, true, false);
    expect(out).toEqual(['here: [secret_1]', '', ' done']);
  });

  it('a kept home leaves the user name inside it to its own choice', () => {
    const c = ctx((f) => f.kind !== 'home');
    expect(redactPieces(['/Users/bob/x'], c, { where: 'a', group: 'g' }, true, false).join('')).toBe('/Users/<user>/x');
    const all = ctx(ALL);
    expect(redactPieces(['/Users/bob/x'], all, { where: 'a', group: 'g' }, true, false).join('')).toBe('~/x');
  });

  it('redacts the exact texts the agent named', () => {
    const c = ctx(ALL, [{ text: 'Project Falcon', kind: 'codename' }]);
    const out = redactPieces(['ship Project Falcon now'], c, { where: 'a', group: 'g' }, true, false);
    expect(out.join('')).toBe('ship [codename_1] now');
  });

  it('masks a preview: the value hidden, other findings in their kind', () => {
    const c = ctx(null);
    redactPieces([`mail ann@example.com with ${KEY} please`], c, { where: 'Message 1', group: 'g' }, true, false);
    const email = c.table.get('email', 'ann@example.com')!;
    expect(email.where).toBe('Message 1');
    expect(email.preview).toBe(`mail \u0001${maskValue('email', 'ann@example.com')}\u0002 with [secret] please`);
    expect(email.preview).not.toContain('ann@example.com');
    const secret = c.table.get('secret', KEY)!;
    expect(secret.preview).toContain('\u0001••••••••\u0002');
    expect(secret.preview).not.toContain('LEAKCANARY');
  });
});

describe('export files', () => {
  const updates = [
    { params: { update: { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'hi from bob' } } } },
    {
      params: { update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'key sk-test-LEAK' } } },
    },
    {
      params: {
        update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'CANARY-0123456789abcdef ok' } },
      },
    },
    {
      params: {
        update: {
          sessionUpdate: 'tool_call',
          toolCallId: 'call_ABCDEFGHIJKLMNOPQRSTUV0123456789',
          rawInput: { path: '/Users/bob/a.txt', '/Users/bob/key.txt': 1, api_key: 'zz-776655' },
          content: [{ type: 'image', mimeType: 'image/png', data: 'iVBORw0KGgo'.repeat(10) }],
        },
      },
    },
    { params: { update: { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'second' } } } },
  ];
  const raw = `${updates.map((u) => JSON.stringify(u)).join('\n')}\nnot json ann@example.com\n`;
  const file: SnapFile = {
    path: 'conversation/updates.jsonl',
    groups: ['conversation'],
    format: 'updates',
    raw,
    label: '',
    messages: true,
  };

  it('walks JSON lines: strings and keys redacted, known ids left, every line still parses, a bad line as text', () => {
    const c = { ...ctx(ALL), known: new Set(['call_ABCDEFGHIJKLMNOPQRSTUV0123456789']) };
    const out = processFile(file, { ctx: c, pictures: new PictureBox(false) });
    const lines = out.trimEnd().split('\n');
    expect(lines).toHaveLength(6);
    for (const line of lines.slice(0, 5)) expect(() => JSON.parse(line) as unknown).not.toThrow();
    expect(out).not.toContain('LEAKCANARY');
    expect(out).not.toContain('/Users/bob');
    expect(out).toContain('call_ABCDEFGHIJKLMNOPQRSTUV0123456789');
    expect(out).toContain('"~/key.txt":1');
    expect(out).toContain('"api_key":"[secret_field_1]"');
    expect(out).toContain('[picture not exported]');
    expect(lines[5]).toBe('not json [email_1]');
    expect(lines[0]).toContain('hi from <user>');
  });

  it('names places by message number and puts pictures in their own files when picked', () => {
    const c = ctx(null);
    const pictures = new PictureBox(true);
    processFile(file, { ctx: c, pictures });
    expect(c.table.get('secret', KEY)?.where).toBe('Message 1');
    expect(c.table.get('email', 'ann@example.com')?.where).toBe('Message 2');
    expect(pictures.list().map((p) => p.path)).toEqual(['pictures/1.png']);
  });
});

describe('model check text', () => {
  it('asks for the strict line form and parses it, skipping anything else', () => {
    expect(CHECK_SYSTEM).toContain('- <message number> | <kind> | <exact text>');
    const rows = parseAgentCheck(
      [
        'Here is what I found:',
        '- 2 | name | Ann Lee',
        '- 3 | codename | `Project Falcon`',
        '- 3 | Host | db7.corp.internal',
        '- x | name | no number',
        '- 4 | code | a | b',
        '- 5 | person | Ann Lee',
        '- 1 | name | x',
        '- none',
      ].join('\n'),
    );
    expect(rows).toEqual([
      { message: 2, kind: 'name', text: 'Ann Lee' },
      { message: 3, kind: 'codename', text: 'Project Falcon' },
      { message: 3, kind: 'hostname', text: 'db7.corp.internal' },
      { message: 4, kind: 'code', text: 'a | b' },
    ]);
  });

  it('tells "nothing found" apart from an answer in another form', () => {
    expect(readCheckAnswer('- none')).toEqual([]);
    expect(readCheckAnswer('Looks fine to me.')).toBeNull();
    expect(readCheckAnswer('')).toBeNull();
    expect(readCheckAnswer('- 1 | name | Ann Lee')).toEqual([{ message: 1, kind: 'name', text: 'Ann Lee' }]);
  });

  it('cuts the text in parts at line ends, up to the cap, and says how much it covers', () => {
    const text = Array.from({ length: 100 }, (_, i) => `line ${String(i).padStart(3, '0')} ${'x'.repeat(90)}`).join(
      '\n',
    );
    const all = checkParts(text, 2_000, 100);
    expect(all.parts.join('')).toBe(text);
    expect(all.checked).toBe(1);
    for (const part of all.parts.slice(0, -1)) expect(part.endsWith('\n')).toBe(true);
    const some = checkParts(text, 2_000, 3);
    expect(some.parts).toHaveLength(3);
    expect(some.checked).toBeGreaterThan(0.5);
    expect(some.checked).toBeLessThan(0.7);
    expect(text.startsWith(some.parts.join(''))).toBe(true);
  });
});
