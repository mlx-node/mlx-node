/**
 * The Context panel's cold sources: the parts of an agent session folder by the agent's bytes / 4 rule, the engine's
 * own count of the newest turn from its trace rows, and the agent's threshold when nothing overrides its default.
 * Fixture items hold filler text only.
 */

import { mkdirSync, mkdtempSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { ContextPartsReader, historyParts, toolParts } from '../src/agent-sessions/context-parts.js';
import type { TranscriptEntry, TurnMetric } from '../src/agent-sessions/types.js';
import type { ApiRequest, WorkerApiContext } from '../src/api/context.js';
import { handleContextCalls } from '../src/api/handlers/context-calls.js';
import {
  compactedSummary,
  DEFAULT_THRESHOLD,
  endCount,
  exactParts,
  joinTurn,
  newestTurn,
  readContextSizes,
  signalsThreshold,
  ThresholdReader,
  type ContextSizes,
  type PromptKinds,
  type TraceCall,
} from '../src/chat/context-sources.js';
import { openDashboardDb } from '../src/db/open.js';

const dirs: string[] = [];
afterEach(() => {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-context-parts-'));
  dirs.push(dir);
  return dir;
}

/** `n` bytes of filler. */
const fill = (n: number): string => 'x'.repeat(n);
const text = (t: string) => ({ type: 'text', text: t });
const user = (t: string, extra: Record<string, unknown> = {}) => ({ type: 'user', content: [text(t)], ...extra });
const lines = (items: readonly unknown[]): string => items.map((item) => JSON.stringify(item)).join('\n') + '\n';

describe('the parts of a session folder', () => {
  it('sizes each kind by the agent’s rule: bytes / 4, 765 per picture, the larger of thinking’s text and cipher', () => {
    const items = [
      { type: 'system', content: fill(400) },
      user(`<user_info>${fill(80)}</user_info><rules>${fill(100)}</rules>`),
      user(`<system-reminder>\nThe following skills are available for use:\n${fill(64)}\n</system-reminder>`, {
        synthetic_reason: 'system_reminder',
      }),
      user(
        `<system-reminder>\nMCP servers currently connecting (tools will become available shortly):\n</system-reminder>`,
        {
          synthetic_reason: 'system_reminder',
        },
      ),
      user(`<system-reminder>${fill(36)}</system-reminder>`, { synthetic_reason: 'project_instructions' }),
      user(`<system-reminder>\nWhile you were idle ${fill(20)}</system-reminder>`, {
        synthetic_reason: 'system_reminder',
      }),
      {
        type: 'user',
        prompt_index: 0,
        content: [
          text(
            `<image_files>${fill(40)}</image_files>\n\n<user_query>\n${fill(40)}<image_files>y</image_files>\n</user_query>`,
          ),
          { type: 'image', url: 'data:image/png;base64,AAAA' },
        ],
      },
      { type: 'reasoning', id: 'r', summary: [{ type: 'summary_text', text: fill(30) }], encrypted_content: fill(80) },
      {
        type: 'assistant',
        content: fill(12),
        model_id: 'm',
        tool_calls: [
          { id: 'c1', name: 'read', arguments: fill(20) },
          { id: 'c2', name: 'read', arguments: fill(8) },
        ],
      },
      { type: 'tool_result', tool_call_id: 'c1', content: fill(200) },
      { type: 'tool_result', tool_call_id: 'c2', content: fill(40), images: [{}] },
      user(`<user_query>${fill(20)}</user_query>`, { synthetic_reason: 'interjection' }),
      user(fill(16), { prompt_index: 1, synthetic_reason: 'task_completed' }),
    ];
    const parts = historyParts(lines(items));
    const reminder = (body: string) => Math.floor(Buffer.byteLength(body) / 4);
    expect(parts.system).toBe(100);
    expect(parts.files).toEqual({
      rules: Math.floor((80 + 100 + 11 + 12 + 7 + 8) / 4) + Math.floor((36 + 35) / 4),
      skills: reminder(
        `<system-reminder>\nThe following skills are available for use:\n${fill(64)}\n</system-reminder>`,
      ),
      mcp: reminder(
        `<system-reminder>\nMCP servers currently connecting (tools will become available shortly):\n</system-reminder>`,
      ),
    });
    expect(parts.summary).toBeNull();
    const query = `<user_query>\n${fill(40)}<image_files>y</image_files>\n</user_query>`;
    expect(parts.kinds).toEqual({
      // The prompt's own block holds what looks like a tag: it stays the person's.
      user: Math.floor((Buffer.byteLength(query) + 2) / 4) + Math.floor((20 + 25) / 4),
      attachments: Math.floor((40 + 27) / 4),
      pictures: 2 * 765,
      replies: 3,
      thinking: 15,
      toolCalls: 5 + 2,
      toolResults: 50 + 10,
      background: reminder(`<system-reminder>\nWhile you were idle ${fill(20)}</system-reminder>`) + 4,
    });
    expect(parts.counts).toEqual({ pictures: 2, toolCalls: 2, toolResults: 2 });
  });

  // mlx-agent v0.3.9 tags the session prefix: it counts as rules by its tag, whatever its first words.
  it('a tagged session prefix is rules; the same text untagged with a prompt index is the user’s', () => {
    const prefix = `<user_info>${fill(40)}</user_info>`;
    const tagged = historyParts(
      lines([
        { type: 'system', content: fill(8) },
        user(prefix, { synthetic_reason: 'session_prefix' }),
        user(fill(24), { synthetic_reason: 'session_prefix' }),
        user(`<user_query>${fill(8)}</user_query>`, { prompt_index: 0 }),
      ]),
    );
    expect(tagged.files.rules).toBe(Math.floor((11 + 40 + 12) / 4) + 6);
    expect(tagged.kinds.user).toBe(Math.floor((12 + 8 + 13) / 4));
    expect(tagged.wire?.map((m) => (m.role === 'u' ? m.label : m.role))).toEqual(['s', 'rules', 'rules', 'typed']);
    const typed = historyParts(lines([user(prefix, { prompt_index: 0 })]));
    expect([typed.files.rules, typed.kinds.user]).toEqual([0, Math.floor((11 + 40 + 12) / 4)]);
  });

  it('after a compaction: the summary, and the prefix the compaction put back counts as rules', () => {
    const parts = historyParts(
      lines([
        { type: 'system', content: fill(8) },
        user(`<user_info>${fill(28)}</user_info>`, { synthetic_reason: 'compaction_meta' }),
        user(`This session is being continued from a previous conversation. ${fill(100)}`, {
          synthetic_reason: 'compaction_meta',
        }),
        user(`<image_files>${fill(10)}</image_files>`, { synthetic_reason: 'compaction_meta' }),
      ]),
    );
    expect(parts.files.rules).toBe(Math.floor((11 + 28 + 12) / 4));
    expect(parts.summary).toBe(Math.floor((63 + 100) / 4));
    expect(parts.kinds.background).toBe(Math.floor((13 + 10 + 14) / 4));
  });

  it('skips a line that does not read, a torn last line included', () => {
    const whole = lines([
      { type: 'system', content: fill(8) },
      { type: 'tool_result', content: fill(40) },
    ]);
    const parts = historyParts(`${whole}not json\n{"type":"tool_result","content":"${fill(400)}`);
    expect(parts.system).toBe(2);
    expect(parts.kinds.toolResults).toBe(10);
    expect(parts.counts.toolResults).toBe(1);
  });

  it('tools: name, description and the parameters as compact JSON, each floored', () => {
    const defs = [
      { type: 'function', function: { name: 'read', description: fill(9), parameters: { type: 'object' } } },
      { type: 'function', function: { name: 'ls', parameters: { a: [1, 2] } } },
    ];
    expect(toolParts(JSON.stringify(defs, null, 2))).toEqual({
      count: 2,
      tokens: Math.floor((4 + 9 + 17) / 4) + Math.floor((2 + 11) / 4),
    });
    expect(toolParts('{')).toBeNull();
    expect(toolParts('{}')).toBeNull();
  });

  it('reads a folder again only when a file changed; no history, no parts', async () => {
    const dir = tempDir();
    const reader = new ContextPartsReader();
    expect(await reader.read(dir)).toBeNull();
    writeFileSync(join(dir, 'chat_history.jsonl'), lines([{ type: 'system', content: fill(40) }]));
    const first = await reader.read(dir);
    expect(first).toMatchObject({ system: 10, tools: null });
    expect(await reader.read(dir)).toBe(first);
    writeFileSync(join(dir, 'tool_definitions.json'), JSON.stringify([{ function: { name: 'abcd' } }]));
    expect(await reader.read(dir)).toMatchObject({ system: 10, tools: { count: 1, tokens: 2 } });
    writeFileSync(join(dir, 'chat_history.jsonl'), lines([{ type: 'system', content: fill(80) }]));
    const old = new Date(Date.now() - 60_000);
    utimesSync(join(dir, 'chat_history.jsonl'), old, old);
    expect(await reader.read(dir)).toMatchObject({ system: 20 });
  });
});

function turnEnd(ts: number, stopReason = 'end_turn'): TranscriptEntry {
  return { kind: 'turn-end', ts, stopReason } as TranscriptEntry;
}

function metric(over: Partial<TurnMetric> = {}): TurnMetric {
  return {
    promptId: 'p-2',
    ts: 10_000,
    inputTokens: 300,
    outputTokens: 30,
    cachedTokens: 0,
    reasoningTokens: 0,
    elapsedMs: 5_000,
    ttftMs: null,
    prefillMs: null,
    prefillTokens: null,
    prefillCalls: null,
    modelCalls: 2,
    decodeTps: null,
    model: 'Qwen3.8-27B',
    ...over,
  };
}

const ENTRIES: TranscriptEntry[] = [
  turnEnd(1_000),
  { kind: 'user', ts: 4_000, text: 'q' } as TranscriptEntry,
  { kind: 'assistant', ts: 9_000, text: 'a' } as TranscriptEntry,
  turnEnd(10_000),
];

function call(over: Partial<TraceCall>): TraceCall {
  return {
    traceId: 't',
    ts: 5_000,
    promptTokens: 100,
    outputTokens: 10,
    reasoningTokens: null,
    promptParts: null,
    toolCount: 22,
    clientSession: null,
    clientCall: null,
    clientTurn: null,
    ...over,
  };
}

describe('the count the newest stored turn end carries (mlx-agent v0.3.9)', () => {
  it('holds while the end is the model’s answer on the conversation’s model and nothing changed the count since', () => {
    expect(endCount(45_726, ENTRIES, [metric()], 'qwen3.8-27b')).toBe(45_726);
    expect(endCount(null, ENTRIES, [metric()], 'Qwen3.8-27B')).toBeNull();
    expect(endCount(45_726, ENTRIES, [metric()], 'qwen3.5-9b')).toBeNull();
    expect(endCount(45_726, [...ENTRIES.slice(0, 3), turnEnd(10_000, 'cancelled')], [metric()], 'Qwen3.8-27B')).toBe(
      null,
    );
    expect(endCount(45_726, ENTRIES, [metric({ copied: true })], 'Qwen3.8-27B')).toBeNull();
    expect(endCount(45_726, ENTRIES, [metric({ modelCalls: 0 })], 'Qwen3.8-27B')).toBeNull();
    expect(endCount(45_726, ENTRIES, [metric({ modelCalls: null })], 'Qwen3.8-27B')).toBeNull();
    const after = (entry: object) => [...ENTRIES, entry as TranscriptEntry];
    expect(endCount(45_726, after({ kind: 'user', ts: 11_000, text: 'q' }), [metric()], 'Qwen3.8-27B')).toBeNull();
    expect(
      endCount(45_726, after({ kind: 'compaction', ts: 11_000, outcome: 'done' }), [metric()], 'Qwen3.8-27B'),
    ).toBeNull();
    expect(
      endCount(45_726, after({ kind: 'compaction', ts: 11_000, outcome: 'failed' }), [metric()], 'Qwen3.8-27B'),
    ).toBe(45_726);
  });

  it('the summary is the newest finished compaction’s own size, none when it told none', () => {
    const done = (ts: number, summaryTokens?: number) =>
      ({ kind: 'compaction', ts, outcome: 'done', ...(summaryTokens === undefined ? {} : { summaryTokens }) }) as const;
    expect(compactedSummary([done(1, 900), done(2, 4_210), { kind: 'compaction', ts: 3, outcome: 'failed' }])).toBe(
      4_210,
    );
    expect(compactedSummary([done(1, 900), done(2)])).toBeNull();
    expect(compactedSummary(ENTRIES)).toBeNull();
  });
});

describe('the engine’s count of the newest turn', () => {
  it('the window runs from the turn’s first entry; only a turn that ended on the model’s answer counts', () => {
    const turn = newestTurn(ENTRIES, [metric()]);
    expect(turn).toEqual({
      promptId: 'p-2',
      model: 'Qwen3.8-27B',
      query: { model: 'Qwen3.8-27B', from: 3_000, to: 13_000 },
      inputTokens: 300,
      outputTokens: 30,
      modelCalls: 2,
    });
    expect(newestTurn([...ENTRIES.slice(0, 3), turnEnd(10_000, 'cancelled')], [metric()])).toBeNull();
    const looped = { ...turnEnd(10_000, 'end_turn'), agentStopped: true as const };
    expect(newestTurn([...ENTRIES.slice(0, 3), looped], [metric()])).toBeNull();
    expect(newestTurn(ENTRIES, [metric({ model: null })])).toBeNull();
    expect(newestTurn(ENTRIES, [metric({ copied: true })])).toBeNull();
    expect(newestTurn(ENTRIES, [])).toBeNull();
    // No entry of the turn before its end: the window is the turn's own time.
    expect(newestTurn([turnEnd(10_000)], [metric()])?.query.from).toBe(4_000);
  });

  it('rows that name the session give the newest turn call; others check themselves by count and sums', () => {
    const turn = newestTurn(ENTRIES, [metric()])!;
    const own = [
      call({ ts: 5_000, promptTokens: 120, outputTokens: 12 }),
      call({ ts: 8_000, promptTokens: 180, outputTokens: 18 }),
    ];
    const other = call({ ts: 6_000, toolCount: 2, promptTokens: 999 });
    const ours = (over: Partial<TraceCall>) => call({ clientSession: 'S', clientCall: 'turn', ...over });
    // Out of order and among another client's calls: the count, the prompt sum and the output sum agree.
    expect(joinTurn([own[1]!, other, own[0]!], 'S', turn, 22)).toBe(198);
    expect(joinTurn([own[0]!], 'S', turn, 22)).toBeNull();
    expect(joinTurn([...own, call({ ts: 9_000, promptTokens: 0, outputTokens: 0 })], 'S', turn, 22)).toBeNull();
    expect(joinTurn([own[0]!, call({ ts: 8_000, promptTokens: 181, outputTokens: 18 })], 'S', turn, 22)).toBeNull();
    expect(joinTurn([own[0]!, call({ ts: 8_000, promptTokens: 180, outputTokens: 17 })], 'S', turn, 22)).toBeNull();
    expect(joinTurn(own, 'S', turn, 21)).toBeNull();
    expect(joinTurn(own, 'S', { ...turn, modelCalls: null }, 22)).toBeNull();
    // A row that names another session is never the turn's.
    expect(joinTurn([own[0]!, { ...own[1]!, clientSession: 'T', clientCall: 'turn' }], 'S', turn, 22)).toBeNull();
    // Named rows: the session's newest turn calls, checked the same way; its side and compact calls are not the turn's.
    const named = own.map((row) => ({ ...row, clientSession: 'S', clientCall: 'turn' }));
    const side = [ours({ ts: 9_500, clientCall: 'side' }), ours({ ts: 9_600, clientCall: 'compact' })];
    expect(joinTurn([...named, ...side], 'S', turn, 22)).toBe(198);
    // The turn before's last call can sit in the window: the newest calls are the turn's.
    const before = ours({ ts: 2_500, promptTokens: 50, outputTokens: 5 });
    expect(joinTurn([before, ...named], 'S', turn, 22)).toBe(198);
    // The final call not indexed yet: the newest named row is not the turn's last.
    expect(joinTurn([before, named[0]!], 'S', turn, 22)).toBeNull();
    expect(joinTurn([named[0]!], 'S', turn, 22)).toBeNull();
    // Named rows that do not add up never fall back to the unnamed ones.
    expect(joinTurn([...own, { ...named[0]!, promptTokens: 7 }], 'S', turn, 22)).toBeNull();
    // A turn a rewind removed can leave a call in the window whose sums match: rows of two turn indexes are no turn.
    const indexed = named.map((row) => ({ ...row, clientTurn: 1 }));
    expect(joinTurn(indexed, 'S', turn, 22)).toBe(198);
    expect(joinTurn([indexed[0]!, { ...indexed[1]!, clientTurn: 2 }], 'S', turn, 22)).toBeNull();
  });

  it('the worker reads the ok calls of the model in the window, oldest first', () => {
    const dir = tempDir();
    const dash = openDashboardDb(join(dir, 'dashboard.db'));
    try {
      const insert = dash.sqlite.prepare(
        `INSERT INTO traces (trace_id, ts, model_key, outcome, prompt_tokens, output_tokens, tool_count,
           client_session, client_call) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      );
      insert.run('a', 5_000, 'M', 'ok', 100, 10, 22, null, null);
      dash.sqlite
        .prepare(
          `UPDATE traces SET reasoning_tokens = 4, prompt_system = 10, prompt_tools = 20, prompt_user = 30,
             prompt_thinking = 5, prompt_text = 15, prompt_tool_calls = 5, prompt_tool_results = 10, prompt_images = 5
           WHERE trace_id = 'a'`,
        )
        .run();
      insert.run('b', 4_000, 'M', 'ok', 90, 9, null, 'S', 'turn');
      insert.run('c', 4_500, 'M', 'error', 1, 1, 22, null, null);
      insert.run('d', 4_600, 'N', 'ok', 1, 1, 22, null, null);
      insert.run('e', 20_000, 'M', 'ok', 1, 1, 22, null, null);
      const ctx = { dash } as unknown as WorkerApiContext;
      const ask = (query: string): ApiRequest => ({
        method: 'GET',
        path: '/api/metrics/context-calls',
        query: new URLSearchParams(query),
        params: {},
        body: null,
      });
      expect(handleContextCalls(ctx, ask('model=M&from=3000&to=13000'))).toEqual({
        calls: [
          call({
            traceId: 'b',
            ts: 4_000,
            promptTokens: 90,
            outputTokens: 9,
            toolCount: null,
            clientSession: 'S',
            clientCall: 'turn',
          }),
          call({
            traceId: 'a',
            reasoningTokens: 4,
            promptParts: {
              system: 10,
              tools: 20,
              user: 30,
              thinking: 5,
              text: 15,
              toolCalls: 5,
              toolResults: 10,
              images: 5,
            },
          }),
        ],
      });
      expect(() => handleContextCalls(ctx, ask('from=1&to=2'))).toThrow();
      expect(() => handleContextCalls(ctx, ask('model=M&from=5&to=1'))).toThrow();
      expect(() => handleContextCalls(ctx, ask('model=M&from=1.5&to=2'))).toThrow();
    } finally {
      dash.close();
    }
  });
});

describe('the engine’s exact parts of the newest turn', () => {
  /** System, rules, skills, one typed prompt with a picture, an answer with thinking and a call, two results. */
  const HISTORY = [
    { type: 'system', content: fill(40) },
    user(`<user_info>${fill(40)}</user_info>`),
    user(`<system-reminder>\nThe following skills are available${fill(40)}`, { synthetic_reason: 'system_reminder' }),
    {
      type: 'user',
      prompt_index: 0,
      content: [text(`<attached_files>${fill(48)}</attached_files><user_query>${fill(19)}</user_query>`)],
    },
    { type: 'reasoning', summary: [{ type: 'summary_text', text: fill(40) }] },
    { type: 'assistant', content: '', tool_calls: [{ id: 'a', name: 'n', arguments: '{}' }] },
    { type: 'assistant', content: '', tool_calls: [{ id: 'b', name: 'n', arguments: '{}' }] },
    { type: 'tool_result', tool_call_id: 'a', content: fill(40) },
    { type: 'tool_result', tool_call_id: 'b', content: fill(40) },
    // The final call's answer: kept in the history, not in its prompt.
    { type: 'reasoning', summary: [{ type: 'summary_text', text: fill(40) }] },
    { type: 'assistant', content: fill(40) },
  ];
  const SIZES: ContextSizes = {
    traceId: 'final',
    promptTokens: 400,
    outputTokens: 50,
    tools: 100,
    open: 2,
    messages: [
      { r: 's', n: 60, th: 0, tc: 0, im: 0 },
      { r: 'u', n: 30, th: 0, tc: 0, im: 0 },
      { r: 'u', n: 40, th: 0, tc: 0, im: 0 },
      { r: 'u', n: 58, th: 0, tc: 0, im: 18 },
      { r: 'a', n: 50, th: 30, tc: 12, im: 0 },
      { r: 't', n: 30, th: 0, tc: 0, im: 0 },
      { r: 't', n: 30, th: 0, tc: 0, im: 0 },
    ],
  };
  const KINDS: PromptKinds = {
    system: 60,
    tools: 100,
    user: 110,
    thinking: 30,
    text: 10,
    toolCalls: 12,
    toolResults: 60,
    images: 18,
  };
  const FINAL = call({
    traceId: 'final',
    promptTokens: 400,
    outputTokens: 50,
    reasoningTokens: 20,
    promptParts: KINDS,
    clientSession: 'S',
    clientCall: 'turn',
  });

  it('the history’s request messages: one system, a message per user item, adjacent answer items as one, a message per result', () => {
    expect(historyParts(lines(HISTORY)).wire).toEqual([
      { role: 's' },
      { role: 'u', label: 'rules', bytes: 63, attached: 0 },
      { role: 'u', label: 'skills', bytes: 92, attached: 0 },
      { role: 'u', label: 'typed', bytes: 125, attached: 81 },
      { role: 'a' },
      { role: 't' },
      { role: 't' },
      { role: 'a' },
    ]);
    // An empty reasoning item sends no block; an item kind with no known mapping, or a line that does not read, none.
    expect(historyParts(lines([{ type: 'reasoning', summary: [] }, user('q')])).wire).toEqual([
      { role: 'u', label: 'typed', bytes: 1, attached: 0 },
    ]);
    expect(historyParts(lines([{ type: 'backend_tool_call' }])).wire).toBeNull();
    expect(historyParts(`${lines([user('q')])}{"type":`).wire).toBeNull();
  });

  it('the size file reads only whole and summing to the prompt', () => {
    const file = {
      v: 1,
      ts: 1,
      ...SIZES,
      messages: SIZES.messages.map(({ r, n, th, tc, im }) => ({ r, n, th, tc, im })),
    };
    expect(readContextSizes(JSON.stringify(file))).toEqual(SIZES);
    const lean = { ...file, messages: [{ r: 's', n: 298 }] };
    expect(readContextSizes(JSON.stringify(lean))?.messages).toEqual([{ r: 's', n: 298, th: 0, tc: 0, im: 0 }]);
    expect(readContextSizes(JSON.stringify({ ...file, promptTokens: 401 }))).toBeNull();
    expect(readContextSizes(JSON.stringify({ ...file, v: 2 }))).toBeNull();
    expect(readContextSizes(JSON.stringify({ ...lean, messages: [{ r: 'x', n: 298 }] }))).toBeNull();
    expect(readContextSizes(JSON.stringify({ ...lean, messages: [{ r: 's', n: 298, th: 299 }] }))).toBeNull();
    expect(readContextSizes('{')).toBeNull();
  });

  it('lays the engine’s sizes over the labels: every part exact, summing to the prompt and the answer', () => {
    const wire = historyParts(lines(HISTORY)).wire;
    const exact = exactParts(FINAL, SIZES, wire);
    expect(exact).toEqual({
      used: 450,
      system: 60,
      tools: 100,
      toolCount: 22,
      files: { rules: 30, skills: 40, mcp: 0 },
      summary: null,
      kinds: {
        user: 14,
        attachments: 26,
        pictures: 18,
        replies: 8 + 2 + 30,
        thinking: 30 + 20,
        toolCalls: 12,
        toolResults: 60,
        background: 0,
      },
      bytesSplit: true,
    });
    const sum = (e: NonNullable<typeof exact>) =>
      e.system +
      e.tools +
      e.files.rules +
      e.files.skills +
      e.files.mcp +
      Object.values(e.kinds).reduce((a, b) => a + b);
    expect(sum(exact!)).toBe(450);
  });

  it('gives none for another call’s file, kinds that disagree, messages that do not line up, or no answer split', () => {
    const wire = historyParts(lines(HISTORY)).wire;
    expect(exactParts({ ...FINAL, traceId: 'older' }, SIZES, wire)).toBeNull();
    expect(exactParts({ ...FINAL, promptParts: { ...KINDS, user: 109, text: 11 } }, SIZES, wire)).toBeNull();
    expect(exactParts({ ...FINAL, promptParts: null }, SIZES, wire)).toBeNull();
    expect(exactParts({ ...FINAL, reasoningTokens: null }, SIZES, wire)).toBeNull();
    expect(exactParts({ ...FINAL, reasoningTokens: 51 }, SIZES, wire)).toBeNull();
    expect(exactParts(FINAL, SIZES, null)).toBeNull();
    expect(exactParts(FINAL, SIZES, wire!.slice(1))).toBeNull();
    // A prompt typed after the answer (no stored end yet): the history has one message more.
    expect(exactParts(FINAL, SIZES, [...wire!, { role: 'u', label: 'typed', bytes: 1, attached: 0 }])).toBeNull();
    const swapped = wire!.map((m, i) => (i === 5 ? { role: 'a' as const } : m));
    expect(exactParts(FINAL, SIZES, swapped)).toBeNull();
  });
});

describe('the agent’s threshold with no record', () => {
  // Mutation: read the guess first → a session whose signals.json names 70 shows the default 85.
  it('the session’s signals.json names the one the agent resolved (v0.3.9); without it, the guess below', async () => {
    const home = tempDir();
    const session = tempDir();
    const reader = new ThresholdReader(tempDir());
    writeFileSync(join(session, 'signals.json'), JSON.stringify({ turnCount: 3, autoCompactThresholdPercent: 70 }));
    expect(await reader.read(home, {}, session)).toBe(70);
    // The agent's resolved value wins over every source the guess would read.
    expect(await reader.read(home, { GROK_AUTO_COMPACT_THRESHOLD_PERCENT: '60' }, session)).toBe(70);
    writeFileSync(join(session, 'signals.json'), JSON.stringify({ turnCount: 3 }));
    expect(await reader.read(home, {}, session)).toBe(DEFAULT_THRESHOLD);
    expect(await reader.read(home, { GROK_AUTO_COMPACT_THRESHOLD_PERCENT: '60' }, session)).toBeNull();
    expect(await reader.read(home, {}, join(session, 'gone'))).toBe(DEFAULT_THRESHOLD);
    expect(signalsThreshold('{"autoCompactThresholdPercent":0}')).toBe(0);
    for (const text of ['{', '[]', '{"autoCompactThresholdPercent":101}', '{"autoCompactThresholdPercent":"70"}']) {
      expect(signalsThreshold(text)).toBeNull();
    }
    expect(signalsThreshold('{"auto_compact_threshold_percent":70}')).toBeNull();
  });

  it('its default, unless the environment or a file of its home can set another', async () => {
    const home = tempDir();
    const system = tempDir();
    const reader = new ThresholdReader(system);
    expect(await reader.read(home, {})).toBe(DEFAULT_THRESHOLD);
    expect(await reader.read(home, { GROK_AUTO_COMPACT_THRESHOLD_PERCENT: '70' })).toBeNull();
    expect(await reader.read(home, { GROK_CONFIG: '{"models":{"max_completion_tokens":8}}' })).toBe(DEFAULT_THRESHOLD);
    expect(await reader.read(home, { GROK_CONFIG: '{"session":{"auto_compact_threshold_percent":70}}' })).toBeNull();
    for (const [dir, name] of [
      [home, 'managed_config.toml'],
      [system, 'managed_config.toml'],
      [system, 'requirements.toml'],
    ] as const) {
      writeFileSync(join(dir, name), '[session]\nauto_compact_threshold_percent = 70\n');
      expect(await reader.read(home, {})).toBeNull();
      rmSync(join(dir, name));
    }
    // A linked config file is read through its link.
    const linked = join(tempDir(), 'config.toml');
    writeFileSync(linked, '[session]\nmodel = "m"\n');
    symlinkSync(linked, join(home, 'config.toml'));
    expect(await reader.read(home, {})).toBe(DEFAULT_THRESHOLD);
    rmSync(join(home, 'config.toml'));
    writeFileSync(join(home, 'config.toml'), '[session]\nmodel = "m"\n');
    writeFileSync(
      join(home, 'models_cache.json'),
      JSON.stringify({ models: [{ auto_compact_threshold_percent: null }] }),
    );
    expect(await reader.read(home, {})).toBe(DEFAULT_THRESHOLD);
    writeFileSync(
      join(home, 'models_cache.json'),
      JSON.stringify({ models: [{ auto_compact_threshold_percent: 70 }] }),
    );
    expect(await reader.read(home, {})).toBeNull();
    writeFileSync(join(home, 'models_cache.json'), '{');
    expect(await reader.read(home, {})).toBeNull();
    rmSync(join(home, 'models_cache.json'));
    writeFileSync(join(home, 'config.toml'), '[session]\nauto_compact_threshold_percent = 70\n');
    expect(await reader.read(home, {})).toBeNull();
    rmSync(join(home, 'config.toml'));
    mkdirSync(join(home, 'requirements.toml'));
    expect(await reader.read(home, {})).toBeNull();
  });
});
