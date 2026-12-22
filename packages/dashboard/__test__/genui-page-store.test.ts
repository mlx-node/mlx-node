/**
 * The page's generated UI store (`ui/src/lib/ui-store.ts`) and the code block to fence alignment
 * (`components/arc-x/gen-ui/align.ts`): pure logic, no addon. The crate fixtures are what the engine sent.
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import type { UiEntry, UiEvent, UiFenceMeta, UiFenceStatus, UiInput, UiNode, UiOp } from '@mlx-node/genui/types';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { alignFences, rootIndex } from '../ui/src/components/arc-x/gen-ui/align.js';
import { fixRange, gridStart, rangeOf } from '../ui/src/components/arc-x/gen-ui/range.js';
import { ChatMarkdownParser } from '../ui/src/lib/chat-markdown-parser.js';
import { answerMarkdown, conversationMarkdown } from '../ui/src/lib/chat-turns.js';
import { createUiEcho, ECHO_LIFE_MS, pressRoute, type UiEcho } from '../ui/src/lib/ui-echo.js';
import { stripUiSource } from '../ui/src/lib/ui-source.js';
import { applyUiOps, type UiEntries, type UiFenceState, uiFromSnapshot, viewsSince } from '../ui/src/lib/ui-store.js';

const FIXTURES = join(import.meta.dirname, '../../../crates/mlx-genui/fixtures');
const NAMES = ['tokyo', 'genui', 'broken', 'budget', 'widgets', 'parts', 'edits'] as const;

interface Fixture {
  steps: { call: string; result: { ops?: UiOp[]; result?: { ops: UiOp[] } } }[];
  snapshot: UiEntry[];
}

function fixture(name: string): Fixture {
  return JSON.parse(readFileSync(join(FIXTURES, `ui-${name}.json`), 'utf8')) as Fixture;
}

function opsOf(step: Fixture['steps'][number]): UiOp[] {
  return (step.call === 'sent' ? step.result.result?.ops : step.result.ops) ?? [];
}

/** Entries, fences and nodes in a fixed order, so a store and a snapshot compare. */
function plain(entries: UiEntries): unknown {
  return [...entries.keys()]
    .sort((a, b) => a - b)
    .map((e) => ({
      e,
      fences: entries.get(e)!.fences.map((fence) => ({
        f: fence.f,
        meta: fence.meta,
        nodes: [...fence.nodes.values()].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)),
        ...(fence.live === undefined ? {} : { live: fence.live }),
      })),
    }));
}

const META: UiFenceMeta = { kind: 'inline', status: 'streaming', head: '<Card', roots: [], errors: [] };

function node(id: string, tag: string, more: Partial<UiNode> = {}): UiNode {
  return { id, tag, props: {}, ...more };
}

describe('applyUiOps', () => {
  it.each(NAMES)('replays the %s fixture to its snapshot', (name) => {
    const data = fixture(name);
    let state = uiFromSnapshot(undefined);
    for (const step of data.steps) state = applyUiOps(state, opsOf(step));
    expect(plain(state)).toEqual(plain(uiFromSnapshot(data.snapshot)));
  });

  it('keeps the objects an event does not touch', () => {
    const start = applyUiOps(uiFromSnapshot(undefined), [
      { op: 'fence', e: 1, f: 0, meta: { ...META, roots: ['0'] } },
      { op: 'node', e: 1, f: 0, node: node('0', 'Card', { kids: ['0/0'] }) },
      { op: 'node', e: 1, f: 0, node: node('0/0', 'Text', { text: 'a' }) },
      { op: 'fence', e: 3, f: 0, meta: { ...META, roots: ['0'] } },
      { op: 'node', e: 3, f: 0, node: node('0', 'Badge', { text: 'x' }) },
    ]);
    const card = start.get(1)!.fences[0]!.nodes.get('0');
    const next = applyUiOps(start, [{ op: 'text', e: 1, f: 0, id: '0/0', append: 'b' }]);
    expect(next).not.toBe(start);
    expect(next.get(3)).toBe(start.get(3));
    expect(next.get(1)!.fences[0]!.nodes.get('0')).toBe(card);
    expect(next.get(1)!.fences[0]!.nodes.get('0/0')!.text).toBe('ab');
    expect(start.get(1)!.fences[0]!.nodes.get('0/0')!.text).toBe('a');
    expect(applyUiOps(next, [])).toBe(next);
    expect(applyUiOps(next, undefined)).toBe(next);
  });

  it('resolves ids after the whole event', () => {
    const state = applyUiOps(uiFromSnapshot(undefined), [
      { op: 'fence', e: 2, f: 0, meta: { ...META, roots: ['0'] } },
      { op: 'node', e: 2, f: 0, node: node('0', 'Table', { kids: ['0/0'] }) },
      { op: 'node', e: 2, f: 0, node: node('0/0', 'Row') },
    ]);
    expect([...state.get(2)!.fences[0]!.nodes.keys()]).toEqual(['0', '0/0']);
  });

  it('drops a fence that cannot take an op until the next sync, and applies the rest', () => {
    const start = applyUiOps(uiFromSnapshot(undefined), [
      { op: 'fence', e: 1, f: 0, meta: { ...META, roots: ['0'] } },
      { op: 'node', e: 1, f: 0, node: node('0', 'Text', { text: 'a' }) },
      { op: 'fence', e: 1, f: 1, meta: { ...META, roots: ['0'] } },
      { op: 'node', e: 1, f: 1, node: node('0', 'Text', { text: 'b' }) },
    ]);
    const broken = applyUiOps(start, [
      { op: 'text', e: 1, f: 0, id: 'missing', append: 'x' },
      { op: 'text', e: 1, f: 1, id: '0', append: 'c' },
    ]);
    expect(broken.get(1)!.fences.map((fence) => fence.f)).toEqual([1]);
    expect(broken.get(1)!.fences[0]!.nodes.get('0')!.text).toBe('bc');
    const later = applyUiOps(broken, [
      { op: 'fence', e: 1, f: 0, meta: { ...META, roots: [] } },
      { op: 'node', e: 1, f: 0, node: node('0', 'Text', { text: 'new' }) },
    ]);
    expect(later.get(1)!.fences.map((fence) => fence.f)).toEqual([1]);
    const synced = uiFromSnapshot([{ e: 1, fences: [{ f: 0, meta: META, nodes: [] }] }]);
    expect(
      applyUiOps(synced, [{ op: 'fence', e: 1, f: 0, meta: { ...META, head: '<Card t' } }]).get(1)!.fences[0]!.meta
        .head,
    ).toBe('<Card t');
  });

  it('drops a fence whose kids do not resolve once the event is in', () => {
    const state = applyUiOps(uiFromSnapshot(undefined), [
      { op: 'fence', e: 1, f: 0, meta: { ...META, roots: ['0'] } },
      { op: 'node', e: 1, f: 0, node: node('0', 'Card', { kids: ['0/0'] }) },
    ]);
    expect(state.get(1)).toBeUndefined();
  });

  it('cuts entries and drops fences', () => {
    const fences = (e: number): UiOp[] => [
      { op: 'fence', e, f: 0, meta: META },
      { op: 'fence', e, f: 1, meta: META },
    ];
    const start = applyUiOps(uiFromSnapshot(undefined), [...fences(1), ...fences(3), ...fences(5)]);
    const dropped = applyUiOps(start, [{ op: 'drop', e: 3, from: 1 }]);
    expect(dropped.get(3)!.fences.map((fence) => fence.f)).toEqual([0]);
    expect(dropped.get(1)).toBe(start.get(1));
    expect(applyUiOps(dropped, [{ op: 'drop', e: 3, from: 0 }]).has(3)).toBe(false);
    const cut = applyUiOps(dropped, [{ op: 'cut', from: 3 }]);
    expect([...cut.keys()]).toEqual([1]);
  });

  it('skips an op it does not know', () => {
    const start = uiFromSnapshot([{ e: 1, fences: [{ f: 0, meta: META, nodes: [] }] }]);
    expect(applyUiOps(start, [{ op: 'later' } as unknown as UiOp])).toBe(start);
  });

  it('leaves out a snapshot fence whose ids do not resolve', () => {
    const state = uiFromSnapshot([
      { e: 1, fences: [{ f: 0, meta: { ...META, roots: ['0'] }, nodes: [] }] },
      { e: 2, fences: [{ f: 1, meta: META, nodes: [] }] },
    ]);
    expect([...state.keys()]).toEqual([2]);
  });
});

function fence(f: number, kind: 'inline' | 'pass', head: string): UiFenceState {
  return { f, meta: { ...META, kind, head }, nodes: new Map() };
}

function code(language: string, text: string): { type: string; language: string; code: string } {
  return { type: 'code_block', language, code: text };
}

describe('viewsSince', () => {
  const views = (entry: number, ...statuses: UiFenceStatus[]): UiEntry => ({
    e: entry,
    fences: statuses.map((status, f) => ({ f, meta: { ...META, status }, nodes: [] })),
  });

  it('changes when a view comes or gets whole, not when a control of it moves', () => {
    const streaming = uiFromSnapshot([views(1, 'settled'), views(3, 'settled', 'streaming')]);
    const whole = uiFromSnapshot([views(1, 'settled'), views(3, 'settled', 'settled')]);
    expect(viewsSince(streaming, 2)).not.toBe(viewsSince(whole, 2));
    expect(viewsSince(whole, 2)).not.toBe(viewsSince(uiFromSnapshot([views(3, 'settled', 'settled', 'waiting')]), 2));
    const moved = applyUiOps(whole, [{ op: 'live', e: 3, f: 0, live: { values: { nights: 4 }, sent: [] } }]);
    expect(viewsSince(moved, 2)).toBe(viewsSince(whole, 2));
  });

  it('reads the newest answer alone', () => {
    const before = uiFromSnapshot([views(1, 'failed')]);
    const after = uiFromSnapshot([views(1, 'settled')]);
    expect(viewsSince(before, 2)).toBe('');
    expect(viewsSince(after, 2)).toBe('');
  });
});

describe('alignFences', () => {
  it('maps root code blocks to fences in order, by kind and head', () => {
    const fences = [fence(0, 'inline', '<Card title="Trip">\n  <Columns>\n'), fence(1, 'pass', '{intent: "x"}')];
    const nodes = [
      { type: 'paragraph' },
      code('ts', 'let a = 1'),
      code('ui', '<Card title="Trip">\n  <Columns>\n    <Stat label="Days"/>'),
      code('ui-request', '{intent: "x"}\n'),
    ];
    const map = alignFences(nodes, fences);
    expect([...map.entries()].map(([at, x]) => [at, x.f])).toEqual([
      [2, 0],
      [3, 1],
    ]);
  });

  it('matches a block whose text is shorter than the head, and skips a fence it does not see', () => {
    const fences = [fence(0, 'inline', '<Badge>one</Badge>'), fence(1, 'inline', '<Badge>two</Badge>')];
    const map = alignFences([code('UI', '<Badge>tw')], fences);
    expect([...map.entries()].map(([at, x]) => [at, x.f])).toEqual([[0, 1]]);
  });

  it('keeps a block as code when no fence matches', () => {
    expect(alignFences([code('ui', '<Stat/>')], [fence(0, 'pass', '<Stat/>')]).size).toBe(0);
    expect(alignFences([code('ui', '<Stat/>')], []).size).toBe(0);
  });

  it('leaves a fence inside a list item as code; the top-level fence with the same head draws its own tree', () => {
    const head = '<Stat label="Nights in the city"';
    const text = `Plan:\n\n- Example:\n\n  \`\`\`ui\n  ${head} value={1}/>\n  \`\`\`\n\nYour view:\n\n\`\`\`ui\n${head} value={2}/>\n\`\`\`\n`;
    const nodes = new ChatMarkdownParser(false, 'md').parse(text, true);
    const top: UiFenceState = {
      f: 0,
      meta: { ...META, status: 'settled', head: `${head} value={2}/>`.slice(0, 32), roots: ['s'] },
      nodes: new Map([['s', node('s', 'Stat', { props: { label: 'Nights in the city', value: 2 } })]]),
    };
    const map = alignFences(nodes, [top]);
    const at = nodes.findIndex((x) => x.type === 'code_block');
    expect(nodes.slice(at + 1).some((x) => x.type === 'code_block')).toBe(false);
    expect([...map.keys()]).toEqual([at]);
    expect(map.get(at)!.nodes.get('s')!.props.value).toBe(2);
  });

  it('gives no fence to a root block whose opener is indented, and the views after it still draw', () => {
    const fences = [fence(0, 'inline', '<Badge>real</Badge>')];
    const text = 'Intro.\n\n ```ui\n <Badge>shown as code</Badge>\n ```\n\n```ui\n<Badge>real</Badge>\n```\n';
    const nodes = new ChatMarkdownParser(false, 'md').parse(text, true);
    const blocks = nodes.flatMap((x, at) => (x.type === 'code_block' ? [at] : []));
    expect(blocks).toHaveLength(2);
    expect([...alignFences(nodes, fences).entries()].map(([at, x]) => [at, x.f])).toEqual([[blocks[1], 0]]);
  });

  it('reads the root index of a markdown node key', () => {
    expect(rootIndex('md-12', 'md')).toBe(12);
    expect(rootIndex('md-1-0', 'md')).toBeUndefined();
    expect(rootIndex('list-1', 'md')).toBeUndefined();
    expect(rootIndex('md-', 'md')).toBeUndefined();
    expect(rootIndex(3, 'md')).toBeUndefined();
  });
});

describe('fixRange', () => {
  const STEP3 = { min: 0, max: 10, step: 3 };

  it('gives the limit at or past it, on the step grid or not', () => {
    expect(fixRange(10, STEP3)).toBe(10);
    expect(fixRange(12, STEP3)).toBe(10);
    expect(fixRange(-2, STEP3)).toBe(0);
    expect(fixRange(9.9, STEP3)).toBe(9);
  });

  it('snaps from the min, or from 0 when there is none', () => {
    expect(fixRange(5, { min: 1, max: 10, step: 3 })).toBe(4);
    const loan = { min: 1000, max: 1_000_000, step: 5000 };
    expect([300_000, 6000, 1200, 0].map((x) => fixRange(x, loan))).toEqual([300_000, 5000, 1000, 1000]);
    // Where Arc's own steps count from: a min that is only a limit is not the first line.
    expect(gridStart(loan)).toBe(0);
    expect(gridStart({ min: 1, max: 9, step: 2 })).toBe(1);
    expect(gridStart({ min: undefined, max: undefined, step: 1 })).toBe(0);
    expect(fixRange(-1, { min: undefined, max: undefined, step: 3 })).toBe(0);
    expect(Object.is(fixRange(-1, { min: undefined, max: undefined, step: 3 }), -0)).toBe(false);
    expect(fixRange(-4.5, { min: undefined, max: undefined, step: 3 })).toBe(-6);
    const fine = { min: 0.123456789123, max: 1, step: 0.5 };
    expect(fixRange(0.2, fine)).toBe(fine.min);
    expect(fixRange(fixRange(0.2, fine), fine)).toBe(fine.min);
  });

  it('rounds float noise off below 1e6 only', () => {
    expect(fixRange(0.1 + 0.2, { min: 0, max: 1, step: 0.1 })).toBe(0.3);
    expect(fixRange(2_000_000.3, { min: undefined, max: undefined, step: 0.1 })).toBeCloseTo(2_000_000.3, 6);
  });

  it('reads a range as the engine does', () => {
    const node = (props: UiNode['props']): UiNode => ({ id: 'n', tag: 'Slider', props });
    expect(rangeOf(node({}), true)).toEqual({ min: 0, max: 100, step: 1 });
    expect(rangeOf(node({}), false)).toEqual({ min: undefined, max: undefined, step: 1 });
    expect(rangeOf(node({ min: 5, max: 2, step: 0 }), false)).toEqual({ min: 5, max: 5, step: 1 });
  });
});

describe('stripUiSource', () => {
  it('drops view fences and joins the blank lines around them', () => {
    const text =
      'Here it is.\n\n```ui\n<Stat label="A" value={1}/>\n```\n\nThen more.\n\n~~~ui-request\n{intent: "x"}\n~~~\n';
    expect(stripUiSource(text)).toBe('Here it is.\n\nThen more.');
  });

  it('keeps other fences, a view fence inside another fence, and text with no view', () => {
    const text = '````md\n```ui\n<Stat/>\n```\n````\n\n```ts\nlet a = 1\n```';
    expect(stripUiSource(text)).toBe(text);
    expect(stripUiSource('plain')).toBe('plain');
  });

  it('keeps a view fence whose opener is indented: only one at column 0 draws as a view', () => {
    const text =
      'Indented:\n\n   ```ui\n   <Stat/>\n   ```\n\n- In a list:\n\n  ```ui\n  <Stat/>\n  ```\n\nNow:\n\n```ui\n<Stat/>\n```';
    expect(stripUiSource(text)).toBe(
      'Indented:\n\n   ```ui\n   <Stat/>\n   ```\n\n- In a list:\n\n  ```ui\n  <Stat/>\n  ```\n\nNow:',
    );
  });

  it('drops an open view fence to the end of the text', () => {
    expect(stripUiSource('Look:\n\n```ui\n<Card title="x">')).toBe('Look:');
  });
});

describe('answerMarkdown', () => {
  it('copies an answer without the source of its views', () => {
    const text = 'Here is the trip.\n\n```ui\n<Stat label="Days" value={5}/>\n```\n\nHave a good one.';
    expect(answerMarkdown([{ kind: 'assistant', ts: 1, text }])).toBe('Here is the trip.\n\nHave a good one.');
  });

  it('copies the source where it stands as code', () => {
    const text = 'Here is the trip.\n\n```ui\n<Stat label="Days" value={5}/>\n```\n\nHave a good one.';
    expect(answerMarkdown([{ kind: 'assistant', ts: 1, text }], { views: false })).toBe(text);
  });
});

describe('conversationMarkdown', () => {
  it('copies the conversation without the source of its views', () => {
    const view = '```ui\n<Stat label="Days" value={5}/>\n```';
    const copied = conversationMarkdown([
      { kind: 'user', ts: 1, text: 'Plan a trip.' },
      { kind: 'assistant', ts: 2, text: `Here is the trip.\n\n${view}\n\nHave a good one.` },
      { kind: 'user', ts: 3, text: 'Only the view.' },
      { kind: 'assistant', ts: 4, text: view },
    ] as Parameters<typeof conversationMarkdown>[0]);
    expect(copied).toBe(
      '## You\n\nPlan a trip.\n\n## Assistant\n\nHere is the trip.\n\nHave a good one.\n\n## You\n\nOnly the view.',
    );
  });
});

describe('createUiEcho', () => {
  const REF = { entry: 1, ordinal: 0, key: '1:0:a' };
  const FRAME_MS = 16;
  let posts: UiInput[];
  let answer: (input: UiInput) => Promise<unknown>;
  let echo: UiEcho;

  /** The host's tree for REF after it applied the inputs up to `n`. */
  function hostAt(
    n: number,
    values: Record<string, number>,
    key = REF.key,
    nodes: UiNode[] = [],
    status: UiFenceStatus = 'settled',
  ): UiEntries {
    const roots = nodes.filter((x) => !nodes.some((parent) => parent.kids?.includes(x.id) === true)).map((x) => x.id);
    const meta: UiFenceMeta = { kind: 'inline', status, head: '', roots, errors: [], key };
    return uiFromSnapshot([{ e: 1, fences: [{ f: 0, meta, nodes, live: { values, sent: [], echo: { page: n } } }] }]);
  }

  beforeEach(() => {
    vi.useFakeTimers();
    posts = [];
    answer = () => Promise.resolve({});
    echo = createUiEcho({
      client: 'page',
      post: (input) => {
        posts.push(input);
        return answer(input);
      },
      message: () => 'The app did not answer.',
      frame: () => new Promise((resolve) => setTimeout(resolve, FRAME_MS)),
    });
  });

  afterEach(() => {
    echo.close();
    vi.useRealTimers();
  });

  it('shows a value at once and sends one input a frame, ending on the last value', async () => {
    echo.input(REF, 'nights', 4);
    echo.input(REF, 'nights', 5);
    echo.input(REF, 'nights', 6);
    expect(echo.local(REF.key).values).toEqual({ nights: 6 });
    await vi.advanceTimersByTimeAsync(FRAME_MS * 3);
    expect(posts.map((input) => [input.value, input.n, input.client])).toEqual([
      [4, 1, 'page'],
      [6, 2, 'page'],
    ]);
  });

  it('keeps an echo until the host applied its input, and the same object while nothing changed', async () => {
    echo.input(REF, 'nights', 4);
    echo.input(REF, 'nights', 5);
    await vi.advanceTimersByTimeAsync(FRAME_MS * 3);
    const before = echo.local(REF.key);
    expect(echo.local(REF.key)).toBe(before);
    echo.confirm(hostAt(1, { nights: 4 }));
    expect(echo.local(REF.key).values).toEqual({ nights: 5 });
    echo.confirm(hostAt(2, { nights: 5 }));
    expect(echo.local(REF.key)).toEqual({ values: null, problem: null });
  });

  it('lets an echo the host never confirms go after its life', async () => {
    const seen = vi.fn();
    echo.subscribe(seen);
    echo.input(REF, 'nights', 4);
    await vi.advanceTimersByTimeAsync(ECHO_LIFE_MS - 1);
    expect(echo.local(REF.key).values).toEqual({ nights: 4 });
    await vi.advanceTimersByTimeAsync(1);
    expect(echo.local(REF.key).values).toBeNull();
    expect(seen).toHaveBeenCalled();
  });

  it('drops the echo of a refused input and shows why, until a later input goes through', async () => {
    answer = () => Promise.reject(new Error('refused'));
    echo.input(REF, 'nights', 9);
    await vi.advanceTimersByTimeAsync(FRAME_MS);
    expect(echo.local(REF.key)).toEqual({ values: null, problem: 'The app did not answer.' });
    answer = () => Promise.resolve({});
    echo.input(REF, 'nights', 3);
    await vi.advanceTimersByTimeAsync(FRAME_MS);
    expect(echo.local(REF.key)).toEqual({ values: { nights: 3 }, problem: null });
  });

  /** A post the test answers by hand. */
  function held(): { answer: (input: UiInput) => Promise<unknown>; settle: (ok: boolean) => void } {
    const pending: { resolve: () => void; reject: (error: Error) => void }[] = [];
    return {
      answer: () =>
        new Promise<unknown>((resolve, reject) => {
          pending.push({ resolve: () => resolve({}), reject });
        }),
      settle: (ok) => {
        const next = pending.shift()!;
        if (ok) next.resolve();
        else next.reject(new Error('refused'));
      },
    };
  }

  const BOOK: UiEvent = { entry: REF.entry, ordinal: REF.ordinal, key: REF.key, node: 'book', kind: 'send' };
  const BOOK_NODE: UiNode = { id: 'book', tag: 'Button', props: { label: 'Book', send: 'Book it.' } };

  // Mutation: release a held action when its last post answers → it is sent before the tree with 7 is in (red).
  it('holds an action until a tree from the host confirms every input of its fence, then reads that tree', async () => {
    const post = held();
    answer = post.answer;
    const sent: [UiEvent, string | undefined][] = [];
    const book = (nights: number): UiNode => ({ id: 'book', tag: 'Button', props: { send: `Book ${nights} nights.` } });
    echo.input(REF, 'nights', 4);
    await vi.advanceTimersByTimeAsync(0);
    echo.input(REF, 'nights', 7);
    echo.action(BOOK, (event, text) => sent.push([event, text]));
    post.settle(true);
    await vi.advanceTimersByTimeAsync(FRAME_MS);
    post.settle(true);
    await vi.advanceTimersByTimeAsync(FRAME_MS);
    expect(posts.map((input) => input.value)).toEqual([4, 7]);
    expect(sent).toEqual([]);
    echo.confirm(hostAt(1, { nights: 4 }, REF.key, [book(4)]));
    expect(sent).toEqual([]);
    echo.confirm(hostAt(2, { nights: 7 }, REF.key, [book(7)]));
    expect(sent).toEqual([[BOOK, 'Book 7 nights.']]);
  });

  it('ends a held action no tree confirms with the echo life: sent with the key the fence has then, or dropped with its fence', async () => {
    const sent: UiEvent[] = [];
    echo.input(REF, 'nights', 7);
    await vi.advanceTimersByTimeAsync(0);
    echo.action(BOOK, (event) => sent.push(event));
    echo.confirm(hostAt(0, { nights: 4 }, '1:0:b', [BOOK_NODE]));
    await vi.advanceTimersByTimeAsync(ECHO_LIFE_MS - 1);
    expect(sent).toEqual([]);
    await vi.advanceTimersByTimeAsync(1);
    expect(sent).toEqual([{ ...BOOK, key: '1:0:b' }]);

    echo.input(REF, 'nights', 8);
    await vi.advanceTimersByTimeAsync(0);
    echo.action(BOOK, (event) => sent.push(event));
    echo.confirm(uiFromSnapshot([]));
    await vi.advanceTimersByTimeAsync(ECHO_LIFE_MS);
    expect(sent).toHaveLength(1);
  });

  // Mutation: the text captured at the press goes → the words say 4 nights while the note holds 7 (red).
  it('sends the words the button has once its fence answers, not the words it had at the press', async () => {
    const post = held();
    answer = post.answer;
    const sent: [UiEvent, string | undefined][] = [];
    echo.input(REF, 'nights', 7);
    await vi.advanceTimersByTimeAsync(0);
    echo.action(BOOK, (event, text) => sent.push([event, text]));
    const book: UiNode = { id: 'book', tag: 'Button', props: { label: 'Book', send: 'Book 7 nights.' } };
    echo.confirm(hostAt(1, { nights: 7 }, REF.key, [book]));
    post.settle(true);
    await vi.advanceTimersByTimeAsync(0);
    expect(sent).toEqual([[BOOK, 'Book 7 nights.']]);
  });

  it('does not send an action after a refused input of its fence; the rollback shows', async () => {
    const post = held();
    answer = post.answer;
    const sent: UiEvent[] = [];
    echo.input(REF, 'nights', 7);
    await vi.advanceTimersByTimeAsync(0);
    echo.action(BOOK, (event) => sent.push(event));
    post.settle(false);
    await vi.advanceTimersByTimeAsync(FRAME_MS);
    expect(sent).toEqual([]);
    expect(echo.local(REF.key)).toEqual({ values: null, problem: 'The app did not answer.' });
  });

  it('sends an action at once when its fence has no input in flight, even while another fence has one', async () => {
    const post = held();
    answer = post.answer;
    const sent: UiEvent[] = [];
    echo.confirm(hostAt(0, {}, REF.key, [BOOK_NODE]));
    echo.input({ entry: 1, ordinal: 1, key: '1:1:a' }, 'size', 'S');
    await vi.advanceTimersByTimeAsync(0);
    echo.action(BOOK, (event) => sent.push(event));
    await vi.advanceTimersByTimeAsync(0);
    expect(sent).toEqual([BOOK]);
    post.settle(true);
  });

  // Mutation: fall back to no check at release → the old words go with a disabled or hidden button (red).
  it.each([
    [
      'its send now starts with / (the engine disables it, with no send)',
      [{ ...BOOK_NODE, props: { label: 'Book', disabled: true } }],
    ],
    ['the engine disables it, with a send', [{ ...BOOK_NODE, props: { ...BOOK_NODE.props, disabled: true } }]],
    ['its send is empty', [{ ...BOOK_NODE, props: { label: 'Book', send: '' } }]],
    ['it has no send', [{ ...BOOK_NODE, props: { label: 'Book' } }]],
    ['its when is false', [{ ...BOOK_NODE, hidden: true as const }]],
    [
      'a part around it is hidden',
      [{ id: 'card', tag: 'Card', props: {}, kids: ['book'], hidden: true as const }, BOOK_NODE],
    ],
    ['it is gone', [{ id: 'other', tag: 'Text', props: {}, text: 'Hi' }]],
    ['its fence is not settled', [BOOK_NODE], 'broken' as const],
  ])(
    'drops a held press when, in the tree that confirms its inputs, %s',
    async (_why, nodes: UiNode[], status?: UiFenceStatus) => {
      const sent: UiEvent[] = [];
      echo.input(REF, 'nights', 0);
      await vi.advanceTimersByTimeAsync(0);
      echo.action(BOOK, (event) => sent.push(event));
      echo.confirm(hostAt(1, { nights: 0 }, REF.key, nodes, status));
      await vi.advanceTimersByTimeAsync(FRAME_MS);
      expect(sent).toEqual([]);
    },
  );

  // Mutation: no Fix check → a Fix goes on a fence that draws its parts again (red).
  it('drops a press that needs no hold the same way, and sends a Fix with its own words only while Fix draws', () => {
    const sent: [UiEvent, string | undefined][] = [];
    const push = (event: UiEvent, text: string | undefined): void => {
      sent.push([event, text]);
    };
    const fix: UiEvent = { ...BOOK, node: '', kind: 'fix' };
    echo.confirm(hostAt(0, {}, REF.key, [{ ...BOOK_NODE, props: { label: 'Book', disabled: true } }]));
    echo.action(BOOK, push);
    echo.action(fix, push);
    echo.confirm(hostAt(0, {}, REF.key, [BOOK_NODE]));
    echo.action(BOOK, push);
    echo.confirm(hostAt(0, {}, REF.key, [], 'broken'));
    echo.action(fix, push);
    expect(sent).toEqual([
      [BOOK, 'Book it.'],
      [fix, undefined],
    ]);
  });

  it('sends a press as Enter would: now when idle, queued while an answer starts or runs, refused while it stops', () => {
    expect(pressRoute('idle')).toBe('send');
    expect(['starting', 'running', 'op'].map((phase) => pressRoute(phase as 'running'))).toEqual([
      'queue',
      'queue',
      'queue',
    ]);
    expect(pressRoute('cancelling')).toBe('refuse');
    expect(pressRoute('creating')).toBe('refuse');
  });

  it('sets and clears the problem of a fence', () => {
    echo.problem(REF, 'That view is being built now.');
    expect(echo.local(REF.key).problem).toBe('That view is being built now.');
    echo.problem(REF, null);
    expect(echo.local(REF.key).problem).toBeNull();
  });
});
