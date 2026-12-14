/** Export for debug: what the rules find in a text, and how a file is redacted with the user's choices. */

import { describe, expect, it } from 'vite-plus/test';

import { formatShotText } from '../src/chat/browser/result-text.js';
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

  it('redacts paths, usernames, hostnames, and secrets inside runtime_governor.jsonl decisions[] and engine/native_errors.log', () => {
    const govFile: SnapFile = {
      path: 'metrics/runtime_governor.jsonl',
      groups: ['metrics'],
      format: 'jsonl',
      raw: `${JSON.stringify({
        proc_key: '1800000000000-42',
        ts: 1800000005000,
        pressure: 'warning',
        decisions: [
          `refused state publish at /Users/bob/.cache/state.bin and /Volumes/ClientX/model.gguf for bob on Bobs-Mac.local key ${KEY}`,
        ],
      })}\n`,
      label: 'metrics/runtime_governor.jsonl',
      messages: false,
    };
    const govOut = processFile(govFile, { ctx: ctx(ALL), pictures: new PictureBox(false) });
    expect(govOut).not.toContain('/Users/bob');
    expect(govOut).not.toContain('/Volumes/ClientX');
    expect(govOut).not.toContain('Bobs-Mac');
    expect(govOut).not.toContain(KEY);
    const govParsed = JSON.parse(govOut.trimEnd()) as { decisions: string[] };
    expect(govParsed.decisions[0]).toContain('~/.cache/state.bin');
    expect(govParsed.decisions[0]).toContain('[secret_1]');

    const errLogFile: SnapFile = {
      path: 'engine/native_errors.log',
      groups: ['setup'],
      format: 'text',
      raw: `2026-12-06 ERROR mmap /Users/bob/models/m.gguf failed for bob on Bobs-Mac.local key ${KEY}\n`,
      label: 'engine/native_errors.log',
      messages: false,
    };
    const errOut = processFile(errLogFile, { ctx: ctx(ALL), pictures: new PictureBox(false) });
    expect(errOut).not.toContain('/Users/bob');
    expect(errOut).not.toContain('Bobs-Mac');
    expect(errOut).not.toContain(KEY);
    expect(errOut).toContain('~/models/m.gguf');
    expect(errOut).toContain('[secret_1]');
  });

  it('names places by message number and puts pictures in their own files when picked', () => {
    const c = ctx(null);
    const pictures = new PictureBox(true);
    processFile(file, { ctx: c, pictures });
    expect(c.table.get('secret', KEY)?.where).toBe('Message 1');
    expect(c.table.get('email', 'ann@example.com')?.where).toBe('Message 2');
    expect(pictures.list().map((p) => p.path)).toEqual(['pictures/1.png']);
  });

  it('extracts embedded data:image lines only in valid 6-line BROWSER_SHOT outputs while redacting headers and leaving placeholders untouched', () => {
    // Long base64 JPEG payload that would otherwise trigger token detection and leak raw image bytes.
    const jpegBytes = Buffer.from([
      0xff,
      0xd8,
      0xff,
      0xe0,
      ...Array.from({ length: 120 }, (_, i) => (i * 37 + 11) & 0xff),
    ]);
    const jpegB64 = jpegBytes.toString('base64');
    const shotHeader = formatShotText({
      url: 'https://shop.example/account?email=ann.lee@example.com',
      title: 'Account for bob',
      width: 1280,
      height: 720,
    });
    const shotText = `${shotHeader}\ndata:image/jpeg;base64,${jpegB64}`;
    const shotUpdates = [
      {
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            toolCallId: 'call_shot_1',
            status: 'completed',
            rawOutput: {
              type: 'MCP',
              server_name: 'mlx_browser',
              tool_name: 'browser_screenshot',
              output: { OkayOutput: shotText },
            },
          },
        },
      },
    ];
    const shotFile: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${shotUpdates.map((u) => JSON.stringify(u)).join('\n')}\n`,
      label: '',
      messages: true,
    };

    const redactedHeader = formatShotText({
      url: 'https://shop.example/account?email=[email_1]',
      title: 'Account for <user>',
      width: 1280,
      height: 720,
    });

    // Pictures unchecked: zero base64 in updates.jsonl, header email & user redacted, no bogus token finding.
    const cOff = ctx(ALL);
    const picOff = new PictureBox(false);
    const outOff = processFile(shotFile, { ctx: cOff, pictures: picOff });
    expect(picOff.count()).toBe(1);
    expect(picOff.list()).toEqual([]);
    expect(outOff).not.toContain(jpegB64);
    expect(outOff).not.toContain('data:image/jpeg;base64');
    expect(cOff.table.list().some((f) => f.kind === 'token')).toBe(false);
    const parsedOff = JSON.parse(outOff.trim()) as {
      params: { update: { rawOutput: { output: { OkayOutput: string } } } };
    };
    expect(parsedOff.params.update.rawOutput.output.OkayOutput).toBe(`${redactedHeader}\n[picture not exported]`);

    // Pictures checked: extracted to pictures/1.jpg with exact bytes, header still redacted, path never redacted even when extra matches "pictures".
    const cOn = ctx(ALL, [{ text: 'pictures', kind: 'codename' }]);
    const picOn = new PictureBox(true);
    const outOn = processFile(shotFile, { ctx: cOn, pictures: picOn });
    expect(picOn.count()).toBe(1);
    expect(picOn.list().map((p) => p.path)).toEqual(['pictures/1.jpg']);
    expect(picOn.list()[0]!.bytes.equals(jpegBytes)).toBe(true);
    expect(outOn).not.toContain(jpegB64);
    expect(cOn.table.list().some((f) => f.kind === 'token')).toBe(false);
    const parsedOn = JSON.parse(outOn.trim()) as {
      params: { update: { rawOutput: { output: { OkayOutput: string } } } };
    };
    expect(parsedOn.params.update.rawOutput.output.OkayOutput).toBe(`${redactedHeader}\npictures/1.jpg`);

    // Standalone data:image/... strings with valid image magic bytes still work identically.
    const standalone: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${JSON.stringify({ params: { update: { sessionUpdate: 'tool_call', img: `data:image/jpeg;base64,${jpegB64}` } } })}\n`,
      label: '',
      messages: true,
    };
    const pStandalone = new PictureBox(true);
    const outStandalone = processFile(standalone, { ctx: ctx(ALL), pictures: pStandalone });
    expect(pStandalone.list().map((p) => p.path)).toEqual(['pictures/1.jpg']);
    expect((JSON.parse(outStandalone.trim()) as { params: { update: { img: string } } }).params.update.img).toBe(
      'pictures/1.jpg',
    );
  });

  it('never moves credential-shaped text on a data:image line in arbitrary multiline JSON fields outside redaction', () => {
    const ghToken = 'ghp_R3alLook1ngT0kenAAAA1111bbbb2222cccc';
    const crafted = [
      {
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            rawOutput: {
              type: 'Bash',
              stdout: `output:\ndata:image/jpeg;base64,${KEY}\ndata:image/png;base64,${ghToken}`,
            },
          },
        },
      },
    ];
    const file: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${crafted.map((u) => JSON.stringify(u)).join('\n')}\n`,
      label: '',
      messages: true,
    };

    for (const keepPictures of [false, true]) {
      const c = ctx(ALL);
      const pics = new PictureBox(keepPictures);
      const out = processFile(file, { ctx: c, pictures: pics });
      expect(pics.count()).toBe(0);
      expect(pics.list()).toEqual([]);
      expect(out).not.toContain(KEY);
      expect(out).not.toContain(ghToken);
      expect(out).not.toContain('pictures/1.');
      expect(c.table.get('secret', KEY)).toBeDefined();
      expect(c.table.get('token', ghToken)).toBeDefined();
    }
  });

  it('refuses picture extraction for crafted BROWSER_SHOT with bad magic bytes or secret payload and falls through to redaction', () => {
    const shotHeader = formatShotText({
      url: 'https://shop.example/page',
      title: 'Shop',
      width: 1280,
      height: 720,
    });
    // 1. Crafted BROWSER_SHOT with non-JPEG bytes (invalid magic bytes) and a secret token in raw text.
    const badMagic = Buffer.from(`NOTAJPEG ${KEY} padding-to-exceed-64-chars-0123456789`).toString('base64');
    // 2. Crafted BROWSER_SHOT with valid JPEG magic bytes whose decoded payload contains the known secret needle.
    const secretInDecoded = Buffer.concat([
      Buffer.from([0xff, 0xd8, 0xff, 0xe0]),
      Buffer.from(`EXIF ${KEY} padding-to-exceed-64-chars-0123456789`),
    ]).toString('base64');
    // 3. Crafted BROWSER_SHOT with valid JPEG magic bytes whose decoded payload contains a Bearer credential.
    const bearerInDecoded = Buffer.concat([
      Buffer.from([0xff, 0xd8, 0xff, 0xe0]),
      Buffer.from('Authorization: Bearer ghp_R3alLook1ngT0kenAAAA1111bbbb2222cccc padding-0123456789'),
    ]).toString('base64');
    // 4. Crafted BROWSER_SHOT with raw secret needle right on line 5.
    const rawSecretLine = `${shotHeader}\ndata:image/jpeg;base64,${KEY}`;

    const mkUpdate = (id: string, text: string) => ({
      params: {
        update: {
          sessionUpdate: 'tool_call_update',
          toolCallId: id,
          status: 'completed',
          rawOutput: {
            type: 'MCP',
            server_name: 'mlx_browser',
            tool_name: 'browser_screenshot',
            output: { OkayOutput: text },
          },
        },
      },
    });
    const file: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${[
        mkUpdate('c1', `${shotHeader}\ndata:image/jpeg;base64,${badMagic}`),
        mkUpdate('c2', `${shotHeader}\ndata:image/jpeg;base64,${secretInDecoded}`),
        mkUpdate('c3', `${shotHeader}\ndata:image/jpeg;base64,${bearerInDecoded}`),
        mkUpdate('c4', rawSecretLine),
      ]
        .map((u) => JSON.stringify(u))
        .join('\n')}\n`,
      label: '',
      messages: true,
    };

    const c = ctx(ALL);
    const pics = new PictureBox(true);
    const out = processFile(file, { ctx: c, pictures: pics });
    expect(pics.count()).toBe(0);
    expect(pics.list()).toEqual([]);
    expect(out).not.toContain(KEY);
    expect(out).not.toContain(secretInDecoded);
    expect(out).not.toContain(bearerInDecoded);
    expect(out).not.toContain('pictures/1.');
    expect(c.table.get('secret', KEY)).toBeDefined();
    expect(c.table.get('token', 'ghp_R3alLook1ngT0kenAAAA1111bbbb2222cccc')).toBeDefined();
    const lines = out.trimEnd().split('\n');
    expect(
      (JSON.parse(lines[1]!) as { params: { update: { rawOutput: { output: { OkayOutput: string } } } } }).params.update
        .rawOutput.output.OkayOutput,
    ).toBe(`${shotHeader}\n[picture not exported]`);
    expect(
      (JSON.parse(lines[2]!) as { params: { update: { rawOutput: { output: { OkayOutput: string } } } } }).params.update
        .rawOutput.output.OkayOutput,
    ).toBe(`${shotHeader}\n[picture not exported]`);
  });

  it('drops valid BROWSER_SHOT images that hit a needle or extra to [picture not exported] whether Pictures is on or off, while recording findings', () => {
    const shotHeader = formatShotText({
      url: 'https://shop.example/page',
      title: 'Shop',
      width: 1280,
      height: 720,
    });
    const jpegWithNeedle = Buffer.concat([
      Buffer.from([0xff, 0xd8, 0xff, 0xe0]),
      Buffer.from(`EXIF ${KEY} `),
      Buffer.from(Array.from({ length: 120 }, (_, i) => (i * 41 + 7) & 0xff)),
    ]).toString('base64');
    const jpegWithExtra = Buffer.concat([
      Buffer.from([0xff, 0xd8, 0xff, 0xe0]),
      Buffer.from('EXIF Project Falcon '),
      Buffer.from(Array.from({ length: 120 }, (_, i) => (i * 53 + 13) & 0xff)),
    ]).toString('base64');
    // Distinct slice of raw base64 that appears inside a normal JPEG to test raw-line extra matching too.
    const plainJpeg = Buffer.from([
      0xff,
      0xd8,
      0xff,
      0xe0,
      ...Array.from({ length: 120 }, (_, i) => (i * 29 + 3) & 0xff),
    ]).toString('base64');
    const rawExtraNeedle = plainJpeg.slice(24, 36);

    const records = [
      {
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            toolCallId: 'call_needle',
            status: 'completed',
            rawOutput: {
              type: 'MCP',
              server_name: 'mlx_browser',
              tool_name: 'browser_screenshot',
              output: { OkayOutput: `${shotHeader}\ndata:image/jpeg;base64,${jpegWithNeedle}` },
            },
          },
        },
      },
      {
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            toolCallId: 'call_extra_decoded',
            status: 'completed',
            rawOutput: {
              type: 'MCP',
              server_name: 'mlx_browser',
              tool_name: 'browser_screenshot',
              output: { OkayOutput: `${shotHeader}\ndata:image/jpeg;base64,${jpegWithExtra}` },
            },
          },
        },
      },
      {
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            toolCallId: 'call_extra_raw',
            status: 'completed',
            rawOutput: {
              type: 'MCP',
              server_name: 'mlx_browser',
              tool_name: 'browser_screenshot',
              output: { OkayOutput: `${shotHeader}\ndata:image/jpeg;base64,${plainJpeg}` },
            },
          },
        },
      },
    ];
    const file: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${records.map((r) => JSON.stringify(r)).join('\n')}\n`,
      label: '',
      messages: true,
    };

    for (const keepPictures of [false, true]) {
      const c = ctx(ALL, [
        { text: 'Project Falcon', kind: 'codename' },
        { text: rawExtraNeedle, kind: 'code' },
      ]);
      const pics = new PictureBox(keepPictures);
      const out = processFile(file, { ctx: c, pictures: pics });
      // Never enters pictures/ even when Pictures is enabled.
      expect(pics.count()).toBe(0);
      expect(pics.list()).toEqual([]);
      // Zero base64 image bytes survive in updates.jsonl even when Pictures is disabled.
      expect(out).not.toContain('data:image/jpeg;base64');
      expect(out).not.toContain(jpegWithNeedle.slice(0, 32));
      expect(out).not.toContain(jpegWithExtra.slice(0, 32));
      expect(out).not.toContain(plainJpeg.slice(0, 32));
      expect(out).not.toContain('pictures/1.');
      const parsed = out
        .trimEnd()
        .split('\n')
        .map((line) => JSON.parse(line) as Record<string, unknown>);
      for (let i = 0; i < 3; i++) {
        const rec = parsed[i] as { params: { update: { rawOutput: { output: { OkayOutput: string } } } } };
        expect(rec.params.update.rawOutput.output.OkayOutput).toBe(`${shotHeader}\n[picture not exported]`);
      }
      // Every secret/extra finding IS recorded, with no bogus base64 token findings.
      expect(c.table.get('secret', KEY)).toBeDefined();
      expect(c.table.get('codename', 'Project Falcon')).toBeDefined();
      expect(c.table.get('code', rawExtraNeedle)).toBeDefined();
      expect(c.table.list().some((f) => f.kind === 'token')).toBe(false);
    }
  });

  it('extracts 6-line BROWSER_SHOT JPEGs in chat_history.jsonl tool_result and role=tool records while leaving non-tool-result strings to redactPieces', () => {
    const jpegBytes = Buffer.from([
      0xff,
      0xd8,
      0xff,
      0xe0,
      ...Array.from({ length: 120 }, (_, i) => (i * 37 + 11) & 0xff),
    ]);
    const jpegB64 = jpegBytes.toString('base64');
    const shotHeader = formatShotText({
      url: 'https://shop.example/account?email=ann.lee@example.com',
      title: 'Account for bob',
      width: 1280,
      height: 720,
    });
    const redactedHeader = formatShotText({
      url: 'https://shop.example/account?email=[email_1]',
      title: 'Account for <user>',
      width: 1280,
      height: 720,
    });
    const shotText = `${shotHeader}\ndata:image/jpeg;base64,${jpegB64}`;

    const historyFile: SnapFile = {
      path: 'conversation/chat_history.jsonl',
      groups: ['conversation'],
      format: 'jsonl',
      raw: `${[
        { type: 'tool_result', tool_call_id: 'c1', content: shotText },
        { role: 'tool', tool_call_id: 'c2', content: shotText },
      ]
        .map((item) => JSON.stringify(item))
        .join('\n')}\n`,
      label: '',
      messages: true,
    };

    // Pictures disabled: replaced with [picture not exported], zero base64 survives, header email/user redacted.
    const cOff = ctx(ALL);
    const picOff = new PictureBox(false);
    const outOff = processFile(historyFile, { ctx: cOff, pictures: picOff });
    expect(picOff.count()).toBe(1);
    expect(picOff.list()).toEqual([]);
    expect(outOff).not.toContain(jpegB64);
    expect(outOff).not.toContain('data:image/jpeg;base64');
    expect(cOff.table.list().some((f) => f.kind === 'token')).toBe(false);
    const linesOff = outOff
      .trimEnd()
      .split('\n')
      .map((line) => JSON.parse(line) as { content: string });
    expect(linesOff[0]!.content).toBe(`${redactedHeader}\n[picture not exported]`);
    expect(linesOff[1]!.content).toBe(`${redactedHeader}\n[picture not exported]`);

    // Pictures enabled: extracted to pictures/1.jpg with exact bytes, header intact and redacted.
    const cOn = ctx(ALL);
    const picOn = new PictureBox(true);
    const outOn = processFile(historyFile, { ctx: cOn, pictures: picOn });
    expect(picOn.count()).toBe(1);
    expect(picOn.list().map((p) => p.path)).toEqual(['pictures/1.jpg']);
    expect(picOn.list()[0]!.bytes.equals(jpegBytes)).toBe(true);
    expect(outOn).not.toContain(jpegB64);
    expect(cOn.table.list().some((f) => f.kind === 'token')).toBe(false);
    const linesOn = outOn
      .trimEnd()
      .split('\n')
      .map((line) => JSON.parse(line) as { content: string });
    expect(linesOn[0]!.content).toBe(`${redactedHeader}\npictures/1.jpg`);
    expect(linesOn[1]!.content).toBe(`${redactedHeader}\npictures/1.jpg`);

    // Non-tool-result JSON strings (user/assistant/generic records) with embedded data:image/jpeg;base64,... are NOT extracted.
    const nonToolFile: SnapFile = {
      path: 'conversation/chat_history.jsonl',
      groups: ['conversation'],
      format: 'jsonl',
      raw: `${[
        { role: 'user', content: shotText },
        { role: 'assistant', content: shotText },
        { note: `prefix data:image/jpeg;base64,${jpegB64}` },
      ]
        .map((item) => JSON.stringify(item))
        .join('\n')}\n`,
      label: '',
      messages: true,
    };
    const cNonTool = ctx(ALL);
    const picNonTool = new PictureBox(true);
    const outNonTool = processFile(nonToolFile, { ctx: cNonTool, pictures: picNonTool });
    expect(picNonTool.count()).toBe(0);
    expect(picNonTool.list()).toEqual([]);
    expect(outNonTool).not.toContain('pictures/1.');
    expect(outNonTool).not.toContain('[picture not exported]');
    expect(outNonTool).not.toContain('ann.lee@example.com');
    expect(cNonTool.table.get('email', 'ann.lee@example.com')).toBeDefined();
  });

  it('keeps standalone data URLs on HEAD behavior: form-feed wrapped GIF withheld when Pictures is off, SVG stays .bin when on, and SVG inside BROWSER_SHOT stays unextracted', () => {
    const gifBytes = Buffer.from([
      0x47,
      0x49,
      0x46,
      0x38,
      0x39,
      0x61, // GIF89a
      ...Array.from({ length: 120 }, (_, i) => (i * 31 + 5) & 0xff),
    ]);
    const gifB64 = gifBytes.toString('base64');
    const formFeedGif = `data:image/gif;base64,${gifB64.slice(0, 64)}\f${gifB64.slice(64)}`;

    const gifFile: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${JSON.stringify({ params: { update: { sessionUpdate: 'tool_call_update', img: formFeedGif } } })}\n`,
      label: '',
      messages: true,
    };

    // Standalone GIF with form-feed `\f` wrapped base64: withheld when Pictures is OFF (`[picture not exported]`, count === 1).
    const cGifOff = ctx(ALL);
    const picGifOff = new PictureBox(false);
    const outGifOff = processFile(gifFile, { ctx: cGifOff, pictures: picGifOff });
    expect(picGifOff.count()).toBe(1);
    expect(picGifOff.list()).toEqual([]);
    expect(outGifOff).not.toContain('data:image/gif;base64');
    expect(outGifOff).not.toContain(gifB64.slice(0, 32));
    expect((JSON.parse(outGifOff.trimEnd()) as { params: { update: { img: string } } }).params.update.img).toBe(
      '[picture not exported]',
    );

    // Pictures ON: exported as pictures/1.gif with exact decoded bytes.
    const cGifOn = ctx(ALL);
    const picGifOn = new PictureBox(true);
    const outGifOn = processFile(gifFile, { ctx: cGifOn, pictures: picGifOn });
    expect(picGifOn.count()).toBe(1);
    expect(picGifOn.list().map((p) => p.path)).toEqual(['pictures/1.gif']);
    expect(picGifOn.list()[0]!.bytes.equals(gifBytes)).toBe(true);
    expect((JSON.parse(outGifOn.trimEnd()) as { params: { update: { img: string } } }).params.update.img).toBe(
      'pictures/1.gif',
    );

    // Standalone SVG data URL: withheld when Pictures is OFF, exported as `.bin` (NOT `.svg`) when Pictures is ON.
    const svgBytes = Buffer.from(
      '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="16" height="16"/></svg>',
      'utf8',
    );
    const svgB64 = svgBytes.toString('base64');
    const svgFile: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${JSON.stringify({
        params: { update: { sessionUpdate: 'tool_call_update', img: `data:image/svg+xml;base64,${svgB64}` } },
      })}\n`,
      label: '',
      messages: true,
    };

    const cSvgOff = ctx(ALL);
    const picSvgOff = new PictureBox(false);
    const outSvgOff = processFile(svgFile, { ctx: cSvgOff, pictures: picSvgOff });
    expect(picSvgOff.count()).toBe(1);
    expect(picSvgOff.list()).toEqual([]);
    expect(outSvgOff).not.toContain('data:image/svg+xml');
    expect(outSvgOff).not.toContain(svgB64.slice(0, 24));
    expect((JSON.parse(outSvgOff.trimEnd()) as { params: { update: { img: string } } }).params.update.img).toBe(
      '[picture not exported]',
    );

    const cSvgOn = ctx(ALL);
    const picSvgOn = new PictureBox(true);
    const outSvgOn = processFile(svgFile, { ctx: cSvgOn, pictures: picSvgOn });
    expect(picSvgOn.count()).toBe(1);
    expect(picSvgOn.list().map((p) => p.path)).toEqual(['pictures/1.bin']);
    expect(picSvgOn.list()[0]!.bytes.equals(svgBytes)).toBe(true);
    expect(outSvgOn).not.toContain('.svg');
    expect((JSON.parse(outSvgOn.trimEnd()) as { params: { update: { img: string } } }).params.update.img).toBe(
      'pictures/1.bin',
    );

    // BROWSER_SHOT stays restricted to raster formats (an SVG line inside BROWSER_SHOT is NOT extracted).
    const shotHeader = formatShotText({
      url: 'https://shop.example/',
      title: 'Shop',
      width: 1280,
      height: 720,
    });
    const svgShotFile: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${JSON.stringify({
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            rawOutput: {
              type: 'MCP',
              server_name: 'mlx_browser',
              tool_name: 'browser_screenshot',
              output: { OkayOutput: `${shotHeader}\ndata:image/svg+xml;base64,${svgB64}` },
            },
          },
        },
      })}\n`,
      label: '',
      messages: true,
    };
    const picShot = new PictureBox(true);
    const outShot = processFile(svgShotFile, { ctx: ctx(ALL), pictures: picShot });
    expect(picShot.count()).toBe(0);
    expect(outShot).not.toContain('pictures/1.');
    expect(outShot).not.toContain('[picture not exported]');
  });

  it('withholds BROWSER_SHOT PNGs whose metadata contains selected redaction text in UTF-8, Latin-1, or UTF-16', () => {
    const pngHeader = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const pad = Buffer.alloc(64, 0x20);
    const shotHeader = formatShotText({
      url: 'https://shop.example/docs',
      title: 'Docs',
      width: 800,
      height: 600,
    });
    const makeShotFile = (pngBytes: Buffer): SnapFile => ({
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${JSON.stringify({
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            rawOutput: {
              type: 'MCP',
              server_name: 'mlx_browser',
              tool_name: 'browser_screenshot',
              output: { OkayOutput: `${shotHeader}\ndata:image/png;base64,${pngBytes.toString('base64')}` },
            },
          },
        },
      })}\n`,
      label: '',
      messages: true,
    });

    // 1. UTF-8 non-ASCII metadata (PNG iTXt-style payload)
    const utf8Secret = '秘密プロジェクトα';
    const utf8Png = Buffer.concat([pngHeader, Buffer.from(`iTXtComment\0\0\0\0\0${utf8Secret}`, 'utf8'), pad]);
    const cUtf8 = ctx(ALL, [{ text: utf8Secret, kind: 'codename' }]);
    const picUtf8 = new PictureBox(true);
    const outUtf8 = processFile(makeShotFile(utf8Png), { ctx: cUtf8, pictures: picUtf8 });
    expect(picUtf8.count()).toBe(0);
    expect(picUtf8.list()).toEqual([]);
    expect(outUtf8).toContain('[picture not exported]');
    expect(outUtf8).not.toContain('data:image/png;base64');
    expect(cUtf8.table.get('codename', utf8Secret)).toBeDefined();
    expect(cUtf8.counts.get('codename')).toBe(1);

    // 2. ISO-8859-1 (Latin-1) non-ASCII metadata (PNG tEXt-style payload)
    const latin1Secret = 'café-privé';
    const latin1Png = Buffer.concat([pngHeader, Buffer.from(`tEXtAuthor\0${latin1Secret}`, 'latin1'), pad]);
    const cLatin1 = ctx(ALL, [{ text: latin1Secret, kind: 'codename' }]);
    const picLatin1 = new PictureBox(true);
    const outLatin1 = processFile(makeShotFile(latin1Png), { ctx: cLatin1, pictures: picLatin1 });
    expect(picLatin1.count()).toBe(0);
    expect(picLatin1.list()).toEqual([]);
    expect(outLatin1).toContain('[picture not exported]');
    expect(outLatin1).not.toContain('data:image/png;base64');
    expect(cLatin1.table.get('codename', latin1Secret)).toBeDefined();
    expect(cLatin1.counts.get('codename')).toBe(1);

    // 3. UTF-16LE metadata (EXIF XPComment-style payload)
    const utf16Secret = 'ProjectAurora';
    const utf16Png = Buffer.concat([pngHeader, Buffer.from(utf16Secret, 'utf16le'), pad]);
    const cUtf16 = ctx(ALL, [{ text: utf16Secret, kind: 'codename' }]);
    const picUtf16 = new PictureBox(true);
    const outUtf16 = processFile(makeShotFile(utf16Png), { ctx: cUtf16, pictures: picUtf16 });
    expect(picUtf16.count()).toBe(0);
    expect(picUtf16.list()).toEqual([]);
    expect(outUtf16).toContain('[picture not exported]');
    expect(outUtf16).not.toContain('data:image/png;base64');
    expect(cUtf16.table.get('codename', utf16Secret)).toBeDefined();
    expect(cUtf16.counts.get('codename')).toBe(1);
  });

  it('withholds trailing-newline BROWSER_SHOT screenshots when Pictures is off even under Keep-all redaction', () => {
    const jpegBytes = Buffer.from([
      0xff,
      0xd8,
      0xff,
      0xe0,
      0x00,
      0x10,
      0x4a,
      0x46,
      0x49,
      0x46,
      ...Array.from({ length: 120 }, (_, i) => (i * 19 + 3) & 0xff),
    ]);
    const jpegB64 = jpegBytes.toString('base64');
    const shotHeader = formatShotText({
      url: 'https://shop.example/page',
      title: 'Shop',
      width: 1280,
      height: 720,
    });
    const trailingShot = `${shotHeader}\ndata:image/jpeg;base64,${jpegB64}\n`;
    const file: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${JSON.stringify({
        params: {
          update: {
            sessionUpdate: 'tool_call_update',
            rawOutput: {
              type: 'MCP',
              server_name: 'mlx_browser',
              tool_name: 'browser_screenshot',
              output: { OkayOutput: trailingShot },
            },
          },
        },
      })}\n`,
      label: '',
      messages: true,
    };

    const keepAll = (): boolean => false;
    const picOff = new PictureBox(false);
    const outOff = processFile(file, { ctx: ctx(keepAll), pictures: picOff });
    expect(picOff.count()).toBe(1);
    expect(picOff.list()).toEqual([]);
    expect(outOff).not.toContain(jpegB64);
    expect(outOff).not.toContain('data:image/jpeg;base64');
    const parsed = JSON.parse(outOff.trimEnd()) as {
      params: { update: { rawOutput: { output: { OkayOutput: string } } } };
    };
    expect(parsed.params.update.rawOutput.output.OkayOutput).toBe(`${shotHeader}\n[picture not exported]\n`);
  });

  it('exports sidecar use_tool BROWSER_SHOT screenshots when Pictures is on, withholds when off, and withholds with findings when carrying a secret or extra', () => {
    const jpegHeader = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46]);
    const pad = Buffer.from(Array.from({ length: 80 }, (_, i) => (i * 23 + 7) & 0xff));
    const cleanJpeg = Buffer.concat([jpegHeader, pad]);
    const utf8SecretJpeg = Buffer.concat([jpegHeader, Buffer.from(`EXIF ${KEY} `), pad]);
    const latin1Secret = 'café-privé';
    const latin1Jpeg = Buffer.concat([jpegHeader, Buffer.from(`EXIF ${latin1Secret} `, 'latin1'), pad]);
    const utf16Secret = 'ProjectAurora';
    const utf16Jpeg = Buffer.concat([jpegHeader, Buffer.from(utf16Secret, 'utf16le'), pad]);

    const shotHeader = formatShotText({
      url: 'https://shop.example/cart?email=ann.lee@example.com',
      title: 'Cart for bob',
      width: 1280,
      height: 800,
    });
    const redactedHeader = formatShotText({
      url: 'https://shop.example/cart?email=[email_1]',
      title: 'Cart for <user>',
      width: 1280,
      height: 800,
    });
    const makeRecord = (callId: string, tail = '') => ({
      params: {
        update: {
          sessionUpdate: 'tool_call_update',
          toolCallId: callId,
          status: 'completed',
          rawOutput: {
            type: 'MCP',
            server_name: 'mlx_browser',
            tool_name: 'browser_screenshot',
            output: { OkayOutput: `${shotHeader}\n[image content will be provided separately]${tail}` },
          },
        },
      },
    });
    const cleanFile: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${JSON.stringify(makeRecord('call_clean', '\r\nnote for bob'))}\n`,
      label: '',
      messages: true,
    };
    const sidecars = new Map<string, Buffer>([
      ['call_clean', cleanJpeg],
      ['call_utf8', utf8SecretJpeg],
      ['call_latin1', latin1Jpeg],
      ['call_utf16', utf16Jpeg],
    ]);
    const readBrowserShot = (callId: string): Buffer | null => sidecars.get(callId) ?? null;

    // Pictures ON: exported to pictures/1.jpg with exact bytes; header and trailing line redacted.
    const picOn = new PictureBox(true);
    const outOn = processFile(cleanFile, { ctx: ctx(ALL), pictures: picOn, readBrowserShot });
    expect(picOn.count()).toBe(1);
    expect(picOn.list().map((p) => p.path)).toEqual(['pictures/1.jpg']);
    expect(picOn.list()[0]!.bytes.equals(cleanJpeg)).toBe(true);
    const parsedOn = JSON.parse(outOn.trimEnd()) as {
      params: { update: { rawOutput: { output: { OkayOutput: string } } } };
    };
    expect(parsedOn.params.update.rawOutput.output.OkayOutput).toBe(
      `${redactedHeader}\npictures/1.jpg\r\nnote for <user>`,
    );

    // Pictures OFF (even under Keep-all): replaced with [picture not exported], counted in scan, zero bytes listed.
    const keepAll = (): boolean => false;
    const picOff = new PictureBox(false);
    const outOff = processFile(cleanFile, { ctx: ctx(keepAll), pictures: picOff, readBrowserShot });
    expect(picOff.count()).toBe(1);
    expect(picOff.list()).toEqual([]);
    const parsedOff = JSON.parse(outOff.trimEnd()) as {
      params: { update: { rawOutput: { output: { OkayOutput: string } } } };
    };
    expect(parsedOff.params.update.rawOutput.output.OkayOutput).toBe(
      `${shotHeader}\n[picture not exported]\r\nnote for bob`,
    );

    // Sidecar JPEGs carrying secrets or extras in UTF-8, Latin-1, or UTF-16LE are withheld with findings recorded.
    const secretFile: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${[makeRecord('call_utf8'), makeRecord('call_latin1'), makeRecord('call_utf16')].map((r) => JSON.stringify(r)).join('\n')}\n`,
      label: '',
      messages: true,
    };
    const cSecret = ctx(ALL, [
      { text: latin1Secret, kind: 'codename' },
      { text: utf16Secret, kind: 'codename' },
    ]);
    const picSecret = new PictureBox(true);
    const outSecret = processFile(secretFile, { ctx: cSecret, pictures: picSecret, readBrowserShot });
    expect(picSecret.count()).toBe(0);
    expect(picSecret.list()).toEqual([]);
    expect(outSecret).not.toContain('pictures/1.');
    for (const line of outSecret.trimEnd().split('\n')) {
      const rec = JSON.parse(line) as { params: { update: { rawOutput: { output: { OkayOutput: string } } } } };
      expect(rec.params.update.rawOutput.output.OkayOutput).toBe(`${redactedHeader}\n[picture not exported]`);
    }
    expect(cSecret.table.get('secret', KEY)).toBeDefined();
    expect(cSecret.table.get('codename', latin1Secret)).toBeDefined();
    expect(cSecret.table.get('codename', utf16Secret)).toBeDefined();
  });

  it('withholds image payloads on truncated or malformed JSON/JSONL lines while catching crafted secret needles and EXIF secrets', () => {
    const jpegBytes = Buffer.from([
      0xff,
      0xd8,
      0xff,
      0xe0,
      0x00,
      0x10,
      0x4a,
      0x46,
      0x49,
      0x46,
      ...Array.from({ length: 120 }, (_, i) => (i * 41 + 17) & 0xff),
    ]);
    const jpegB64 = jpegBytes.toString('base64');
    // Pick a cut length with len % 4 === 1 to test orphan-char trimming during decode.
    const cutLenMod1 = jpegB64.length - ((jpegB64.length - 1) % 4);
    expect(cutLenMod1 % 4).toBe(1);
    const jpegCutMod1 = jpegB64.slice(0, cutLenMod1);
    const jpegEscapedSlashes = jpegCutMod1.split('/').join('\\/');

    const pngBytes = Buffer.from([
      0x89,
      0x50,
      0x4e,
      0x47,
      0x0d,
      0x0a,
      0x1a,
      0x0a,
      ...Array.from({ length: 100 }, (_, i) => (i * 29 + 5) & 0xff),
    ]);
    const pngCut = pngBytes.toString('base64').slice(0, 81); // len % 4 === 1

    const exifSecretJpeg = Buffer.concat([
      Buffer.from([0xff, 0xd8, 0xff, 0xe1]),
      Buffer.from(`EXIF ${KEY} `),
      Buffer.from(Array.from({ length: 90 }, (_, i) => (i * 17 + 3) & 0xff)),
    ]).toString('base64');
    const exifCut = exifSecretJpeg.slice(0, exifSecretJpeg.length - 3);

    const ghToken = 'ghp_R3alLook1ngT0kenAAAA1111bbbb2222cccc';

    const malformedUpdates: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw:
        [
          // 1. Truncated BROWSER_SHOT data URL with len % 4 === 1 and JSON-escaped `\/` slashes.
          `{"params":{"update":{"sessionUpdate":"tool_call_update","rawOutput":{"output":{"OkayOutput":"BROWSER_SHOT\\nurl: https://shop.example/u/bob\\ntitle: T\\nsize: 1x1\\nfull: no\\ndata:image/jpeg;base64,${jpegEscapedSlashes}`,
          // 2. Truncated user_message_chunk {"type":"image","data":"iVBOR... cut before mimeType.
          `{"params":{"update":{"sessionUpdate":"user_message_chunk","content":{"type":"image","data":"${pngCut}`,
          // 3. Truncated ReadFile ImageContent cut at 5-char JPEG magic "/9j/4" before mime_type.
          `{"params":{"update":{"sessionUpdate":"tool_call_update","rawOutput":{"type":"ReadFile","ImageContent":{"data":"/9j/4`,
          // 4. Truncated JPEG with EXIF secret (must record secret finding and emit [picture not exported]).
          `{"params":{"update":{"sessionUpdate":"tool_call_update","rawOutput":{"output":{"OkayOutput":"BROWSER_SHOT\\nurl: https://x\\ntitle: t\\nsize: 1x1\\nfull: no\\ndata:image/jpeg;base64,${exifCut}`,
          // 5. Crafted secret needles after data:image/ prefix and inside non-image "data" (plus nested image object).
          `{"bad":true,"a":"data:image/jpeg;base64,${KEY}","b":"data:image/png;base64,${ghToken}","type":"bash","nested":{"type":"image"},"data":"${KEY}"`,
          // 6. Escaped \"data\" inside a string value must NOT be mistaken for an image field.
          `{"note":"escaped \\"data\\":\\"${KEY}\\" and bob`,
        ].join('\n') + '\n',
      label: '',
      messages: true,
    };

    for (const keepPictures of [false, true]) {
      const c = ctx(ALL);
      const pics = new PictureBox(keepPictures);
      const out = processFile(malformedUpdates, { ctx: c, pictures: pics });
      // Truncated/malformed payloads NEVER enter PictureBox even when Pictures is ON.
      expect(pics.count()).toBe(0);
      expect(pics.list()).toEqual([]);
      expect(out).not.toContain(jpegEscapedSlashes.slice(0, 24));
      expect(out).not.toContain(pngCut.slice(0, 24));
      expect(out).not.toContain('/9j/4');
      expect(out).not.toContain(exifCut.slice(0, 24));
      expect(out).not.toContain(KEY);
      expect(out).not.toContain(ghToken);
      const lines = out.trimEnd().split('\n');
      expect(lines[0]).toContain('https://shop.example/u/<user>');
      expect(lines[0]).toContain('[picture not exported]');
      expect(lines[1]).toBe(
        '{"params":{"update":{"sessionUpdate":"user_message_chunk","content":{"type":"image","data":"[picture not exported]',
      );
      expect(lines[2]).toBe(
        '{"params":{"update":{"sessionUpdate":"tool_call_update","rawOutput":{"type":"ReadFile","ImageContent":{"data":"[picture not exported]',
      );
      expect(lines[3]).toContain('[picture not exported]');
      expect(lines[4]).not.toContain('[picture not exported]');
      expect(lines[4]).toContain('[secret_1]');
      expect(lines[4]).toContain('[token_1]');
      expect(lines[5]).not.toContain('[picture not exported]');
      expect(lines[5]).toContain('[secret_1]');
      expect(lines[5]).toContain('<user>');
      expect(c.table.get('secret', KEY)).toBeDefined();
      expect(c.table.get('token', ghToken)).toBeDefined();
    }

    // EXIF secret on truncated line under Pictures OFF + Keep-all: STILL withheld and secret recorded!
    const keepAll = (): boolean => false;
    const cExifOnly = ctx(keepAll);
    const picExifOnly = new PictureBox(false);
    const exifLineFile: SnapFile = {
      path: 'conversation/chat_history.jsonl',
      groups: ['conversation'],
      format: 'jsonl',
      raw: `{"role":"tool","content":"data:image/jpeg;base64,${exifCut}\n`,
      label: 'conversation/chat_history.jsonl',
      messages: false,
    };
    const outExifOnly = processFile(exifLineFile, { ctx: cExifOnly, pictures: picExifOnly });
    expect(picExifOnly.count()).toBe(0);
    expect(outExifOnly).toBe('{"role":"tool","content":"[picture not exported]\n');
    expect(cExifOnly.table.get('secret', KEY)).toBeDefined();

    // Malformed .json file also withholds embedded image payloads.
    const badJson: SnapFile = {
      path: 'agent/prompt_context.json',
      groups: ['agent'],
      format: 'json',
      raw: `{"img":{"type":"image","data":"${pngCut}`,
      label: 'agent/prompt_context.json',
      messages: false,
    };
    const picJson = new PictureBox(true);
    const outJson = processFile(badJson, { ctx: ctx(ALL), pictures: picJson });
    expect(picJson.count()).toBe(0);
    expect(outJson).toBe('{"img":{"type":"image","data":"[picture not exported]');
  });

  it('scans malformed JSON lines with thousands of unmatched data:image/ prefixes in linear time', () => {
    const repeated = `{"note":"${'data:image/'.repeat(20_000)}`;
    const file: SnapFile = {
      path: 'conversation/updates.jsonl',
      groups: ['conversation'],
      format: 'updates',
      raw: `${repeated}\n`,
      label: '',
      messages: true,
    };
    const start = performance.now();
    const pic = new PictureBox(false);
    const out = processFile(file, { ctx: ctx(ALL), pictures: pic });
    const elapsedMs = performance.now() - start;
    expect(pic.count()).toBe(0);
    expect(out).toBe(`${repeated}\n`);
    expect(elapsedMs).toBeLessThan(1_000);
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
