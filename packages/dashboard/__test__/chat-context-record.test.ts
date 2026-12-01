/**
 * The context record: the `session/prompt` reply's own count (its self-check), the record's file (numbers, ids and the
 * agent's fixed rows only, mode 0600) and when it still holds the conversation's count.
 */

import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import type { TranscriptEntry, TurnMetric } from '../src/agent-sessions/types.js';
import { endsOnAnswer, readPromptResult, type SessionInfoFacts } from '../src/chat/acp/messages.js';
import {
  ContextStore,
  measuredReply,
  readContextRecord,
  recordMatches,
  recordParts,
  type ContextRecord,
} from '../src/chat/context-record.js';

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-context-record-'));
  dirs.push(dir);
  return dir;
}

const PROMPT = 'bc9b132d-1690-4931-9549-07fbc4c54958';
const MODEL = 'Qwen3.8-27B-UD-Q4_K_XL';

const info: SessionInfoFacts = {
  agentName: 'grok-build-plan',
  model: MODEL,
  apiBackend: 'Messages',
  toolDefinitionsCount: 22,
  systemPromptTokens: 3_002,
  toolDefinitionsTokens: 8_661,
  usageCategories: [
    { label: 'Skills', detail: '43 skills', tokens: 5_053 },
    { label: 'MCP servers', detail: '1 server', tokens: 532 },
    { label: 'Notes', detail: '2 notes', tokens: 10 },
    { label: 'AGENTS.md', detail: 'see /Users/someone/AGENTS.md', tokens: 400 },
    { label: 'Workflows', detail: '1 workflow', tokens: null },
    { label: 'Skills', detail: '1 skill', tokens: 7 },
  ],
  used: 28_537,
  total: 262_144,
  messageTokens: 25_535,
  freeTokens: 233_607,
  compactionCount: 0,
  autoCompactThresholdPercent: 85,
  turnIndex: 3,
};

const PARTS = {
  system: 3_002,
  toolCount: 22,
  tools: 8_661,
  threshold: 85,
  categories: [
    { label: 'Skills', tokens: 5_053, detail: '43 skills' },
    { label: 'MCP servers', tokens: 532, detail: '1 server' },
    { label: 'AGENTS.md', tokens: 400, detail: '' },
  ],
};

const RECORD: ContextRecord = {
  v: 1,
  promptId: PROMPT,
  used: 45_726,
  model: MODEL,
  at: 1_796_022_066_263,
  parts: PARTS,
};

function metric(promptId: string): TurnMetric {
  return {
    promptId,
    ts: 1,
    inputTokens: 0,
    outputTokens: 0,
    cachedTokens: 0,
    reasoningTokens: 0,
    elapsedMs: null,
    ttftMs: null,
    prefillMs: null,
    prefillTokens: null,
    prefillCalls: null,
    modelCalls: 1,
    decodeTps: null,
    model: null,
  };
}

describe('readPromptResult', () => {
  it('reads the prompt id and the counts of the reply; a count that is not a whole number of at least 0 is none', () => {
    const meta = { promptId: PROMPT, totalTokens: 45_726, inputTokens: 44_111, outputTokens: 1_615, modelId: MODEL };
    expect(readPromptResult({ stopReason: 'end_turn', _meta: meta })).toEqual({
      stopReason: 'end_turn',
      cancellationCategory: null,
      promptId: PROMPT,
      totalTokens: 45_726,
      inputTokens: 44_111,
      outputTokens: 1_615,
    });
    expect(
      readPromptResult({
        stopReason: 'end_turn',
        _meta: { promptId: '', totalTokens: -1, inputTokens: 1.5, outputTokens: '3' },
      }),
    ).toMatchObject({ promptId: null, totalTokens: null, inputTokens: null, outputTokens: null });
    expect(readPromptResult(null)).toMatchObject({ stopReason: null, promptId: null, totalTokens: null });
  });
});

describe('endsOnAnswer', () => {
  it('only a reply that ended on the model’s own answer: a stop or a loop stop keeps an older answer’s counts', () => {
    const facts = readPromptResult({ stopReason: 'end_turn', _meta: { promptId: PROMPT } });
    expect(endsOnAnswer(facts)).toBe(true);
    expect(endsOnAnswer({ ...facts, stopReason: 'max_tokens' })).toBe(true);
    expect(endsOnAnswer({ ...facts, stopReason: 'refusal' })).toBe(true);
    expect(endsOnAnswer({ ...facts, stopReason: 'cancelled', cancellationCategory: 'UserCancelled' })).toBe(false);
    expect(endsOnAnswer({ ...facts, stopReason: 'cancelled' })).toBe(false);
    expect(endsOnAnswer({ ...facts, cancellationCategory: 'action_stationarity' })).toBe(false);
    expect(endsOnAnswer({ ...facts, stopReason: null })).toBe(false);
  });
});

describe('measuredReply', () => {
  it('takes the total only when it is the last call’s prompt plus output, under an id-shaped prompt id', () => {
    const reply = { promptId: PROMPT, totalTokens: 45_726, inputTokens: 44_111, outputTokens: 1_615 };
    expect(measuredReply(reply)).toEqual({ promptId: PROMPT, used: 45_726 });
    // A compaction's reseed moved the total off the last call's sum.
    expect(measuredReply({ ...reply, totalTokens: 45_900 })).toBeNull();
    // A wake has no reply; a reply with no last call has no prompt or output.
    expect(measuredReply({})).toBeNull();
    expect(measuredReply({ promptId: PROMPT, totalTokens: 45_726, outputTokens: 1_615 })).toBeNull();
    expect(measuredReply({ promptId: PROMPT, totalTokens: 0, inputTokens: 0, outputTokens: 0 })).toBeNull();
    expect(measuredReply({ ...reply, promptId: '../x' })).toBeNull();
  });
});

describe('recordParts', () => {
  it('keeps the agent’s own rows with their count and a detail of the row’s noun; no window or a missing number is none', () => {
    expect(recordParts(info)).toEqual(PARTS);
    expect(recordParts({ ...info, total: 0 })).toBeNull();
    expect(recordParts({ ...info, autoCompactThresholdPercent: null })).toBeNull();
    expect(recordParts(null)).toBeNull();
  });
});

describe('recordMatches', () => {
  const end: TranscriptEntry = { kind: 'turn-end', ts: 2, stopReason: 'end_turn' };
  const compacted: TranscriptEntry = { kind: 'compaction', ts: 3, outcome: 'done' };

  it('holds while its prompt ended the newest turn on the same model and no compaction finished after that end', () => {
    expect(recordMatches(RECORD, [end], [metric(PROMPT)], MODEL)).toBe(true);
    // A wake or a turn with no measured reply ended since.
    expect(recordMatches(RECORD, [end, end], [metric(PROMPT), metric('wake-1')], MODEL)).toBe(false);
    expect(recordMatches(RECORD, [end], [metric(PROMPT)], 'Inkling-2-Mini-UD-Q4_K_XL')).toBe(false);
    expect(recordMatches(RECORD, [end, compacted], [metric(PROMPT)], MODEL)).toBe(false);
    expect(recordMatches(RECORD, [end, { ...compacted, outcome: 'failed' }], [metric(PROMPT)], MODEL)).toBe(true);
    // A prompt or an answer's step with no stored end since: the agent died mid-turn, or a wake never ended.
    const prompt: TranscriptEntry = { kind: 'user', ts: 4, text: 'two', promptIndex: 1 };
    const said: TranscriptEntry = { kind: 'assistant', ts: 5, text: 'Partial.' };
    expect(recordMatches(RECORD, [end, prompt, said], [metric(PROMPT)], MODEL)).toBe(false);
    expect(recordMatches(RECORD, [end, said], [metric(PROMPT)], MODEL)).toBe(false);
    // A rewind cut the turn.
    expect(recordMatches(RECORD, [], [], MODEL)).toBe(false);
  });
});

describe('readContextRecord', () => {
  it('a file that does not read back as a record is none', () => {
    const text = (over: Record<string, unknown>): string => JSON.stringify({ ...RECORD, ...over });
    expect(readContextRecord(JSON.stringify(RECORD))).toEqual(RECORD);
    expect(readContextRecord(text({ parts: null }))).toEqual({ ...RECORD, parts: null });
    expect(readContextRecord('{')).toBeNull();
    expect(readContextRecord(text({ v: 2 }))).toBeNull();
    expect(readContextRecord(text({ promptId: '../x' }))).toBeNull();
    expect(readContextRecord(text({ used: 0 }))).toBeNull();
    expect(readContextRecord(text({ model: '' }))).toBeNull();
    expect(readContextRecord(text({ parts: { ...PARTS, threshold: 101 } }))).toBeNull();
    // A row that is not the agent's own is dropped, not kept.
    const odd = text({ parts: { ...PARTS, categories: [{ label: 'Notes', tokens: 1, detail: 'a b' }] } });
    expect(readContextRecord(odd)?.parts?.categories).toEqual([]);
  });
});

describe('ContextStore', () => {
  it('writes the record whole with mode 0600, a read waits for a write asked before it, and a delete is for good', async () => {
    const dir = join(tempDir(), 'context');
    const store = new ContextStore(dir);
    const path = join(dir, 'c-1.json');
    await store.write('c-1', Promise.resolve(RECORD));
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(statSync(dir).mode & 0o777).toBe(0o700);
    expect(Object.keys(JSON.parse(readFileSync(path, 'utf8')) as object)).toEqual([
      'v',
      'promptId',
      'used',
      'model',
      'at',
      'parts',
    ]);
    expect(await store.read('c-1')).toEqual(RECORD);

    let give: (record: ContextRecord) => void = () => {};
    const later = store.write(
      'c-1',
      new Promise<ContextRecord>((resolve) => {
        give = resolve;
      }),
    );
    const read = store.read('c-1');
    give({ ...RECORD, used: 50_000 });
    await later;
    expect((await read)?.used).toBe(50_000);

    // New parts only for the same prompt: a newer turn's record is never written over.
    await store.refresh('c-1', 'another-prompt', { ...PARTS, system: 1 });
    expect((await store.read('c-1'))?.parts?.system).toBe(3_002);
    await store.refresh('c-1', PROMPT, { ...PARTS, system: 1 });
    expect((await store.read('c-1'))?.parts?.system).toBe(1);

    await store.remove('c-1');
    expect(existsSync(path)).toBe(false);
    await expect(store.write('c-1', Promise.resolve(RECORD))).rejects.toThrow();
    expect(existsSync(path)).toBe(false);
    await store.settled();
  });

  it('two turn ends write in turn order however late each split comes; a delete while one waits leaves no file', async () => {
    const dir = tempDir();
    const store = new ContextStore(dir);
    let first: (record: ContextRecord) => void = () => {};
    const slow = store.write('c-2', new Promise<ContextRecord>((resolve) => (first = resolve)));
    const fast = store.write('c-2', Promise.resolve({ ...RECORD, promptId: 'p-2', used: 60_000 }));
    first({ ...RECORD, promptId: 'p-1', used: 50_000 });
    await Promise.all([slow, fast]);
    expect(await store.read('c-2')).toMatchObject({ promptId: 'p-2', used: 60_000 });

    let pending: (record: ContextRecord) => void = () => {};
    const waiting = store.write('c-2', new Promise<ContextRecord>((resolve) => (pending = resolve)));
    const removed = store.remove('c-2');
    const after = store.write('c-2', Promise.resolve(RECORD));
    pending(RECORD);
    await waiting;
    await removed;
    await expect(after).rejects.toThrow();
    expect(existsSync(join(dir, 'c-2.json'))).toBe(false);
    await store.refresh('c-2', PROMPT, PARTS);
    expect(existsSync(join(dir, 'c-2.json'))).toBe(false);
  });

  it('reads nothing through a link, a bad id or a file too large', async () => {
    const dir = tempDir();
    const store = new ContextStore(dir);
    const outside = join(tempDir(), 'record.json');
    writeFileSync(outside, JSON.stringify(RECORD));
    symlinkSync(outside, join(dir, 'c-link.json'));
    expect(await store.read('c-link')).toBeNull();
    expect(await store.read('../c-1')).toBeNull();
    await expect(store.write('../c-1', Promise.resolve(RECORD))).rejects.toThrow();
    writeFileSync(join(dir, 'c-big.json'), `${JSON.stringify(RECORD)}${' '.repeat(70_000)}`);
    expect(await store.read('c-big')).toBeNull();
  });
});
