/**
 * The Work settings file (`defaultPermissionMode` beside `claudeCode`), the body of its route, and the New screen's
 * draft slot under a default: the default shows when the draft has no pick, a pick below it (Ask too) is kept and
 * wins at create, and a pick above it needs its own confirm.
 */

import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { PermissionDraft } from '../src/chat/draft-mode.js';
import { markOf, readPermissionLine, type ShownLine } from '../src/chat/permission-log.js';
import { createConversationInput, workSettingsInput } from '../src/chat/route-input.js';
import type { PermissionMode } from '../src/chat/types.js';
import { parseWorkSettings, readWorkSettingsSync, writeWorkSettings } from '../src/chat/work-settings.js';

describe('work-settings.json', () => {
  it('reads the default mode; a missing or bad value is Ask and keeps claudeCode', () => {
    const read = (body: unknown): unknown => parseWorkSettings(JSON.stringify(body));
    expect(read({ version: 1, claudeCode: false, defaultPermissionMode: 'bypass' })).toEqual({
      claudeCode: false,
      defaultPermissionMode: 'bypass',
      maxAnswerTokens: 65536,
      autoCompactTokens: {},
    });
    expect(read({ version: 1, claudeCode: true, defaultPermissionMode: 'auto' })).toEqual({
      claudeCode: true,
      defaultPermissionMode: 'auto',
      maxAnswerTokens: 65536,
      autoCompactTokens: {},
    });
    for (const bad of [undefined, null, 'Bypass', 'yolo', 2, true, ['auto'], { mode: 'auto' }]) {
      expect([bad, read({ version: 1, claudeCode: false, defaultPermissionMode: bad })]).toEqual([
        bad,
        { claudeCode: false, defaultPermissionMode: 'ask', maxAnswerTokens: 65536, autoCompactTokens: {} },
      ]);
    }
    // The file of an older build: no default.
    expect(read({ version: 1, claudeCode: false })).toEqual({
      claudeCode: false,
      defaultPermissionMode: 'ask',
      maxAnswerTokens: 65536,
      autoCompactTokens: {},
    });
    for (const body of [
      { version: 2, claudeCode: false, defaultPermissionMode: 'bypass' },
      { defaultPermissionMode: 'bypass' },
    ]) {
      expect(read(body)).toEqual({
        claudeCode: true,
        defaultPermissionMode: 'ask',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
    }
    expect(parseWorkSettings('{')).toEqual({
      claudeCode: true,
      defaultPermissionMode: 'ask',
      maxAnswerTokens: 65536,
      autoCompactTokens: {},
    });
  });

  it('reads a stored maxAnswerTokens; a missing or out-of-range value is the default', () => {
    const read = (body: unknown): number => parseWorkSettings(JSON.stringify(body)).maxAnswerTokens;
    expect(read({ version: 1, claudeCode: true, maxAnswerTokens: 32768 })).toBe(32768);
    expect(read({ version: 1, claudeCode: true, maxAnswerTokens: 1024 })).toBe(1024);
    expect(read({ version: 1, claudeCode: true, maxAnswerTokens: 131072 })).toBe(131072);
    for (const bad of [undefined, null, '32768', 0, -5, 1023, 131073, 1.5, true, [32768]]) {
      expect(read({ version: 1, claudeCode: true, maxAnswerTokens: bad })).toBe(65536);
    }
  });

  it('reads the stored auto-compact limits, one per base model without case; an entry that is no limit is left out', () => {
    const read = (autoCompactTokens: unknown): unknown =>
      parseWorkSettings(JSON.stringify({ version: 1, claudeCode: true, autoCompactTokens })).autoCompactTokens;
    expect(read({ 'Qwen3.8-27B': 204800, 'gemma-4-12b': 16384, x: 1048576 })).toEqual({
      'qwen3.8-27b': 204800,
      'gemma-4-12b': 16384,
      x: 1048576,
    });
    expect(read({ a: null, b: '204800', c: 16383, d: 1048577, e: 20480.5, '': 204800, ok: 51200 })).toEqual({
      ok: 51200,
    });
    for (const bad of [undefined, null, 204800, '204800', true, [204800]]) expect(read(bad)).toEqual({});
  });

  it('writes version 1 with every field, 0600, and reads it back', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-work-settings-'));
    try {
      const path = join(root, 'chat', 'work-settings.json');
      expect(readWorkSettingsSync(path)).toEqual({
        claudeCode: true,
        defaultPermissionMode: 'ask',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
      await writeWorkSettings(path, {
        claudeCode: false,
        defaultPermissionMode: 'auto',
        maxAnswerTokens: 32768,
        autoCompactTokens: { 'qwen3.8-27b': 204800 },
      });
      expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual({
        version: 1,
        claudeCode: false,
        defaultPermissionMode: 'auto',
        maxAnswerTokens: 32768,
        autoCompactTokens: { 'qwen3.8-27b': 204800 },
      });
      expect(statSync(path).mode & 0o777).toBe(0o600);
      expect(readWorkSettingsSync(path)).toEqual({
        claudeCode: false,
        defaultPermissionMode: 'auto',
        maxAnswerTokens: 32768,
        autoCompactTokens: { 'qwen3.8-27b': 204800 },
      });
      writeFileSync(path, 'not json');
      expect(readWorkSettingsSync(path)).toEqual({
        claudeCode: true,
        defaultPermissionMode: 'ask',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe('PUT /api/chat/work/settings body', () => {
  it('takes one field, `up` and `temp` only with the default', () => {
    expect(workSettingsInput({ claudeCode: false })).toEqual({ claudeCode: false, up: false });
    expect(workSettingsInput({ defaultPermissionMode: 'ask' })).toEqual({ defaultPermissionMode: 'ask', up: false });
    expect(workSettingsInput({ defaultPermissionMode: 'bypass', up: true })).toEqual({
      defaultPermissionMode: 'bypass',
      up: true,
    });
    expect(workSettingsInput({ defaultPermissionMode: 'auto', up: true, temp: '/tmp' })).toEqual({
      defaultPermissionMode: 'auto',
      up: true,
      temp: '/tmp',
    });
    for (const body of [
      { claudeCode: true, defaultPermissionMode: 'auto' },
      { claudeCode: true, defaultPermissionMode: 'auto', up: true },
      { claudeCode: false, temp: '/tmp' },
      { defaultPermissionMode: 'auto', up: true, temp: '' },
      {},
      { up: true },
      { claudeCode: false, up: true },
      { defaultPermissionMode: 'Bypass' },
      { defaultPermissionMode: null },
      { defaultPermissionMode: 'auto', up: 'true' },
      { defaultPermissionMode: 'auto', mode: 'work' },
      [],
      null,
    ]) {
      expect(() => workSettingsInput(body)).toThrow();
    }
  });

  it('takes the limit of one base model on its own, within bounds; null is Auto', () => {
    for (const tokens of [null, 16384, 204800, 1048576]) {
      expect(workSettingsInput({ autoCompactTokens: { 'Qwen3.8-27B': tokens } })).toEqual({
        autoCompactTokens: { base: 'Qwen3.8-27B', tokens },
      });
    }
    for (const body of [
      ...[0, 16383, 1048577, 20480.5, '204800', undefined].map((tokens) => ({ autoCompactTokens: { a: tokens } })),
      { autoCompactTokens: {} },
      { autoCompactTokens: { a: 204800, b: 204800 } },
      { autoCompactTokens: { '': 204800 } },
      { autoCompactTokens: { ['a'.repeat(201)]: 204800 } },
      { autoCompactTokens: null },
      { autoCompactTokens: [204800] },
      { autoCompactTokens: 204800 },
      { autoCompactTokens: { a: null }, maxAnswerTokens: 32768 },
      { autoCompactTokens: { a: null }, up: true },
      { claudeCode: null },
      { maxAnswerTokens: null },
    ]) {
      expect(() => workSettingsInput(body)).toThrow();
    }
  });

  it('takes maxAnswerTokens on its own, within bounds', () => {
    expect(workSettingsInput({ maxAnswerTokens: 32768 })).toEqual({ maxAnswerTokens: 32768 });
    expect(workSettingsInput({ maxAnswerTokens: 1024 })).toEqual({ maxAnswerTokens: 1024 });
    expect(workSettingsInput({ maxAnswerTokens: 131072 })).toEqual({ maxAnswerTokens: 131072 });
    for (const body of [
      { maxAnswerTokens: 0 },
      { maxAnswerTokens: 1023 },
      { maxAnswerTokens: 131073 },
      { maxAnswerTokens: 1.5 },
      { maxAnswerTokens: '32768' },
      { maxAnswerTokens: null },
      { claudeCode: false, maxAnswerTokens: 32768 },
      { defaultPermissionMode: 'ask', maxAnswerTokens: 32768 },
      { maxAnswerTokens: 32768, up: true },
    ]) {
      expect(() => workSettingsInput(body)).toThrow();
    }
  });
});

describe('the draft slot under a default', () => {
  const slot = (initial: PermissionMode): { draft: PermissionDraft; set: (mode: PermissionMode) => void } => {
    let mode = initial;
    return { draft: new PermissionDraft(() => mode), set: (next) => (mode = next) };
  };

  it('no pick: the draft shows the default and a create takes it, marked as the default', () => {
    const { draft } = slot('bypass');
    expect(draft.modeOf('d1')).toBe('bypass');
    expect(draft.shown()).toBeNull();
    expect(draft.claim('d1', '/p', 'c1', 'bypass')).toEqual({ mode: 'bypass', by: 'default' });
    // The draft made its conversation: a later move down goes there (`spent`), and a second create gets nothing.
    expect(draft.spent('d1')).toBe('c1');
    expect(draft.claim('d1', '/p', 'c2', 'bypass')).toBeNull();
  });

  it('an Ask default gives nothing to a draft with no pick, and no create without a draft', () => {
    const { draft, set } = slot('ask');
    expect(draft.claim('d1', '/p', 'c1', 'ask')).toBeNull();
    expect(draft.spent('d1')).toBeNull();
    set('bypass');
    expect(draft.claim(undefined, '/p', 'c2', 'bypass')).toBeNull();
  });

  it('a pick below the default, Ask too, is kept and wins at create', () => {
    const { draft } = slot('bypass');
    draft.lower('d1', 'ask');
    expect(draft.modeOf('d1')).toBe('ask');
    expect(draft.shown()).toEqual({ draft: 'd1', mode: 'ask' });
    expect(draft.claim('d1', '/p', 'c1', 'ask')).toBeNull();
    draft.lower('d2', 'auto');
    expect(draft.shown()).toEqual({ draft: 'd2', mode: 'auto' });
    // Made in any folder: a move down needs no folder check.
    expect(draft.claim('d2', '/other', 'c2', 'auto')).toEqual({ mode: 'auto', by: 'user' });
  });

  it('a pick below the default is fixed: the default moving later does not move it', () => {
    const { draft, set } = slot('bypass');
    draft.lower('d1', 'auto');
    set('ask');
    expect(draft.modeOf('d1')).toBe('auto');
    expect(draft.shown()).toEqual({ draft: 'd1', mode: 'auto' });
    set('bypass');
    expect(draft.modeOf('d1')).toBe('auto');
    expect(draft.claim('d1', '/p', 'c1', 'auto')).toEqual({ mode: 'auto', by: 'user' });
  });

  it('a confirmed pick beats the default and keeps its folder law', () => {
    const { draft, set } = slot('bypass');
    draft.lower('d1', 'ask');
    draft.set('d1', 'auto', '/p');
    expect(draft.modeOf('d1')).toBe('auto');
    set('ask');
    expect(draft.modeOf('d1')).toBe('auto');
    expect(draft.claim('d1', '/p', 'c1', 'auto')).toEqual({ mode: 'auto', by: 'user' });
    draft.set('d2', 'bypass', '/p');
    expect(draft.claim('d2', '/other', 'c2', 'bypass')).toBeNull();
    // Moved down to Ask: Ask is the draft's own pick, under an Ask default too, and a raised default does not lift it.
    set('ask');
    draft.set('d3', 'bypass', '/p');
    draft.lower('d3', 'ask');
    expect(draft.shown()).toEqual({ draft: 'd3', mode: 'ask' });
    set('bypass');
    expect(draft.modeOf('d3')).toBe('ask');
    expect(draft.claim('d3', '/p', 'c3', 'bypass')).toBeNull();
    // A draft that leaves drops only its own slot.
    draft.lower('d4', 'auto');
    expect(draft.leave('d3')).toBe(false);
    expect(draft.shown()).toEqual({ draft: 'd4', mode: 'auto' });
    expect(draft.leave('d4')).toBe(true);
    expect(draft.shown()).toBeNull();
  });

  it('no grant passes the mode the page showed: the default, a pick below it, or a confirmed pick', () => {
    const { draft } = slot('bypass');
    expect(draft.claim('d1', '/p', 'c1', 'ask')).toBeNull();
    expect(draft.spent('d1')).toBeNull();
    expect(draft.claim('d2', '/p', 'c2', 'auto')).toEqual({ mode: 'auto', by: 'default' });
    draft.lower('d3', 'auto');
    expect(draft.claim('d3', '/p', 'c3', 'ask')).toBeNull();
    draft.set('d4', 'bypass', '/p');
    expect(draft.claim('d4', '/p', 'c4', 'auto')).toEqual({ mode: 'auto', by: 'user' });
    draft.set('d5', 'bypass', '/p');
    expect(draft.claim('d5', '/p', 'c5', 'ask')).toBeNull();
  });

  it('one slot: a pick of another draft replaces it, and that draft shows the default again', () => {
    const { draft } = slot('bypass');
    draft.lower('d1', 'ask');
    draft.lower('d2', 'auto');
    expect(draft.modeOf('d1')).toBe('bypass');
    expect(draft.modeOf('d2')).toBe('auto');
    expect(draft.clear()).toBe(true);
    expect(draft.modeOf('d2')).toBe('bypass');
  });
});

describe('create body: shownMode', () => {
  it('goes with a draft; a value that is not a mode is Ask', () => {
    const base = { mode: 'work', text: 'hi', cwd: '/p', draft: 'd1' };
    expect(createConversationInput({ ...base, shownMode: 'bypass' }).shownMode).toBe('bypass');
    expect(createConversationInput({ ...base, shownMode: 'auto' }).shownMode).toBe('auto');
    for (const bad of ['Bypass', 'yolo', '']) {
      expect(createConversationInput({ ...base, shownMode: bad }).shownMode).toBe('ask');
    }
    expect(createConversationInput(base).shownMode).toBeUndefined();
    expect(() => createConversationInput({ mode: 'work', text: 'hi', cwd: '/p', shownMode: 'ask' })).toThrow();
    expect(() => createConversationInput({ mode: 'chat', text: 'hi', shownMode: 'ask' })).toThrow();
  });
});

describe('a mode line by the default', () => {
  it('is read only as the first move up from Ask, and reaches the mark', () => {
    const read = (line: object): unknown => readPermissionLine(JSON.stringify(line));
    for (const mode of ['auto', 'bypass'] as const) {
      const line = { kind: 'mode', at: 1, mode, from: 'ask', by: 'default' } as const;
      expect(read(line)).toEqual(line);
      const place = { home: '/h', agentHome: '/h', cwd: '/h/p' };
      expect(markOf(line as ShownLine, place)).toEqual(line);
    }
    expect(read({ kind: 'mode', at: 1, mode: 'ask', from: 'ask', by: 'default' })).toBeNull();
    expect(read({ kind: 'mode', at: 1, mode: 'bypass', from: 'auto', by: 'default' })).toBeNull();
    expect(read({ kind: 'mode', at: 1, mode: 'bypass', from: 'ask', by: 'settings' })).toBeNull();
  });
});
