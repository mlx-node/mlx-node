/**
 * One `Conversation` with a UI feed on the real engine, and two pages: one that draws views (`ui: 1`) and one that
 * does not. The plain page gets today's events (no `ui`, no ui-only event, no gap in `seq`); the other gets the trees
 * in `sync` and the ops after each batch, with its own `seq`.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { UpdateLine } from '../src/agent-sessions/transcript.js';
import { Conversation, type HostView } from '../src/chat/conversation.js';
import type { ConversationEvent, ConversationInfo } from '../src/chat/types.js';
import { ConversationUiFeed, UI_STORE_DELAY_MS } from '../src/chat/ui/feed.js';
import { noUiRecords, type UiRecords } from '../src/chat/ui/store.js';
import type { GenuiModule, UiEntry, UiPassAsk } from '../src/chat/ui/types.js';

const genui = (await import('@mlx-node/genui')) as GenuiModule;

const INFO: ConversationInfo = {
  id: 'c-genui',
  mode: 'chat',
  title: '',
  cwd: null,
  modelId: 'm',
  createdAt: 1,
  updatedAt: 1,
  hot: true,
  permissionMode: 'ask',
};
const HOST: HostView = {
  turn: null,
  interactions: [],
  compaction: null,
  hookRun: null,
  recap: null,
  runs: [],
  live: { helpers: [], agents: [], tasks: [], schedules: [], reports: [], stoppedByYou: [] },
  commands: null,
};

const ANSWER = [
  'Here is the trip at a glance.\n\n```ui\n<Card title="Trip">\n  <Stat label="Days" value={5}/>\n</Card>\n```\n\n',
  'Then choose.\n\n```ui\n<Choice prompt="How?">\n  <Option send="Show me train times.">Train</Option>\n</Choice>\n```\n',
].join('');

type Sync = Extract<ConversationEvent, { type: 'sync' }>;

function chunk(text: string): UpdateLine {
  return {
    xai: false,
    update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text } },
    meta: undefined,
  };
}

interface Rig {
  conversation: Conversation;
  feed: ConversationUiFeed;
  needles: string[];
}

function rig(): Rig {
  const needles: string[] = [];
  const conversation = new Conversation(INFO, { needles: () => needles, flushMs: 60_000 });
  conversation.seed([{ kind: 'user', ts: 1, text: 'genui', promptIndex: 0 }], [], null);
  const feed = new ConversationUiFeed({
    docs: new genui.UiDocs(null),
    view: () => conversation.shownEntries(),
    records: noUiRecords(),
    writable: false,
    save: async () => {},
  });
  expect(conversation.setUiFeed(feed)).toBe(true);
  return { conversation, feed, needles };
}

/** The answer in 9-character chunks, each flushed as the 33 ms timer would. */
function stream(conversation: Conversation, text: string): void {
  for (let i = 0; i < text.length; i += 9) {
    conversation.applyLine(chunk(text.slice(i, i + 9)));
    conversation.flush();
  }
}

function statuses(entries: readonly UiEntry[]): string[][] {
  return entries.flatMap((e) => e.fences.map((f) => [f.meta.kind, f.meta.status]));
}

/** Every `seq` after the first `sync` is the one before it plus one. */
function gapless(events: readonly ConversationEvent[]): boolean {
  return events.every((e, i) => i === 0 || e.seq === events[i - 1]!.seq + 1);
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe('a conversation with a UI feed', () => {
  // Mutation: send `ui` to every page, or a ui-only event to the plain page → red.
  it('a plain page gets no `ui` and no ui-only event, with no gap; the other page gets the trees', () => {
    const { conversation, feed } = rig();
    const plain: ConversationEvent[] = [];
    const opted: ConversationEvent[] = [];
    conversation.attach((e) => plain.push(e), HOST);
    conversation.attach((e) => opted.push(e), HOST, { ui: 1 });
    expect((opted[0] as Sync).ui).toEqual([]);
    expect(plain[0]).not.toHaveProperty('ui');
    stream(conversation, ANSWER);
    conversation.turnEnded({ turnId: 't1', outcome: 'completed' });

    expect(plain.some((e) => 'ui' in e)).toBe(false);
    expect(plain.some((e) => e.type === 'ops' && e.ops.length === 0)).toBe(false);
    expect(gapless(plain)).toBe(true);
    expect(gapless(opted)).toBe(true);
    expect(opted.some((e) => e.type === 'ops' && e.ui !== undefined && e.ui.length > 0)).toBe(true);
    // The same transcript ops reach both pages.
    const ops = (events: ConversationEvent[]) => events.flatMap((e) => (e.type === 'ops' ? e.ops : []));
    expect(ops(opted)).toEqual(ops(plain));
    expect(statuses(feed.snapshot())).toEqual([
      ['inline', 'settled'],
      ['inline', 'settled'],
    ]);

    // A page that attaches now gets the trees in its `sync`.
    const late: ConversationEvent[] = [];
    conversation.attach((e) => late.push(e), HOST, { ui: 1 });
    expect(statuses((late[0] as Sync).ui!)).toEqual([
      ['inline', 'settled'],
      ['inline', 'settled'],
    ]);
  });

  // Mutation: one shared `seq` for both pages → the plain page sees a gap (red).
  it('each page keeps its own seq through a resync and a cut', () => {
    const { conversation } = rig();
    const plain: ConversationEvent[] = [];
    const opted: ConversationEvent[] = [];
    conversation.attach((e) => plain.push(e), HOST);
    conversation.attach((e) => opted.push(e), HOST, { ui: 1 });
    // The last fence settles at the end with no text: one ui-only event, for the page that draws views only.
    stream(conversation, `${ANSWER}\nMore.\n\n\`\`\`ui\n<Badge>ok</Badge>\n`);
    conversation.turnEnded({ turnId: 't1', outcome: 'completed' });
    expect(opted.at(-1)!.seq).toBe(plain.at(-1)!.seq + 1);

    conversation.resync(HOST);
    expect([plain.at(-1)!.type, opted.at(-1)!.type]).toEqual(['sync', 'sync']);
    expect(statuses((opted.at(-1) as Sync).ui!)).toHaveLength(3);
    expect(plain.at(-1)).not.toHaveProperty('ui');

    conversation.cut(1, HOST);
    expect((opted.at(-1) as Sync).ui).toEqual([]);
    expect(gapless(plain)).toBe(true);
    expect(gapless(opted)).toBe(true);
  });

  // Mutation: the feed reads the end of an answer only with new text → the fence never settles (red).
  it('an answer that ends with no last text still settles its fence', () => {
    const { conversation, feed } = rig();
    const opted: ConversationEvent[] = [];
    conversation.attach((e) => opted.push(e), HOST, { ui: 1 });
    stream(conversation, 'Here.\n\n```ui\n<Badge>ok</Badge>\n');
    expect(statuses(feed.snapshot())).toEqual([['inline', 'streaming']]);
    conversation.turnEnded({ turnId: 't1', outcome: 'completed' });
    const settle = opted.at(-2)!;
    expect(settle).toMatchObject({ type: 'ops', ops: [] });
    expect(statuses(feed.snapshot())).toEqual([['inline', 'settled']]);
  });

  // Mutation: a re-key `set` cuts the entry from the engine → the fence is dropped and drawn again (red).
  it('a key found while the answer streams gives node ops, not a drop', () => {
    const { conversation, needles } = rig();
    const opted: ConversationEvent[] = [];
    conversation.attach((e) => opted.push(e), HOST, { ui: 1 });
    stream(conversation, 'Here.\n\n```ui\n<Card title="T">\n  <Badge>tok-SECRET1 ok</Badge>\n</Card>\n');
    needles.push('tok-SECRET1');
    conversation.attach(() => {}, HOST, { ui: 1 });
    const rekey = opted.at(-1)!;
    expect(rekey.type === 'ops' && rekey.ops[0]?.op).toBe('set');
    const ui = rekey.type === 'ops' ? (rekey.ui ?? []) : [];
    expect(ui.some((op) => op.op === 'drop' || op.op === 'cut')).toBe(false);
    expect(ui).toContainEqual(expect.objectContaining({ op: 'node', node: expect.objectContaining({ tag: 'Badge' }) }));
    expect(JSON.stringify(ui)).not.toContain('tok-SECRET1');
  });

  // Mutation: a key found after the answer ended re-reads only open entries → a new page's trees hold the key (red).
  it('a key found after the answer ended is gone from the trees of a new page and of the open ones', () => {
    const { conversation, feed, needles } = rig();
    const opted: ConversationEvent[] = [];
    conversation.attach((e) => opted.push(e), HOST, { ui: 1 });
    stream(conversation, 'Here.\n\n```ui\n<Card title="T">\n  <Badge>tok-SECRET2 ok</Badge>\n</Card>\n```\n');
    conversation.turnEnded({ turnId: 't1', outcome: 'completed' });
    expect(JSON.stringify(feed.snapshot())).toContain('tok-SECRET2');
    needles.push('tok-SECRET2');
    const late: ConversationEvent[] = [];
    conversation.attach((e) => late.push(e), HOST, { ui: 1 });
    const sync = late[0] as Sync;
    expect(JSON.stringify(sync.entries)).not.toContain('tok-SECRET2');
    expect(JSON.stringify(sync.ui)).not.toContain('tok-SECRET2');
    expect(statuses(sync.ui!)).toEqual([['inline', 'settled']]);
    const fixes = opted.at(-1)!;
    expect(fixes.type === 'ops' && fixes.ui !== undefined && fixes.ui.length > 0).toBe(true);
    expect(JSON.stringify(feed.snapshot())).not.toContain('tok-SECRET2');
  });

  // Mutation: no `rekey` of the feed when the keys change → the pass view and the file keep the key (red).
  it('a key found after a pass stored its result is gone from the pass view and from the file', async () => {
    const needles: string[] = [];
    const asks: UiPassAsk[] = [];
    const saved: UiRecords[] = [];
    const conversation = new Conversation(INFO, { needles: () => needles, flushMs: 60_000 });
    conversation.seed([{ kind: 'user', ts: 1, text: 'genui', promptIndex: 0 }], [], null);
    const feed = new ConversationUiFeed({
      docs: new genui.UiDocs(null),
      view: () => conversation.shownEntries(),
      records: noUiRecords(),
      writable: true,
      save: async (records) => {
        saved.push(structuredClone(records));
      },
      onAsks: (found) => asks.push(...found),
    });
    conversation.setUiFeed(feed);
    const opted: ConversationEvent[] = [];
    conversation.attach((e) => opted.push(e), HOST, { ui: 1 });
    stream(conversation, 'Your key is tok-SECRET3.\n\n```ui-request\n{intent: "show the key", data: {n: 1}}\n```\n');
    conversation.turnEnded({ turnId: 't1', outcome: 'completed' });
    await Promise.resolve();
    const ref = { entry: asks[0]!.entry, ordinal: asks[0]!.ordinal, key: asks[0]!.key };
    const drawn = '```ui\n<Card title="Key">\n  <Badge>tok-SECRET3</Badge>\n</Card>\n```\n';
    feed.pass(ref, drawn, true);
    feed.storePass(ref.key, { text: drawn, status: 'settled', rounds: 1, model: 'm', at: 1 });

    needles.push('tok-SECRET3');
    const late: ConversationEvent[] = [];
    conversation.attach((e) => late.push(e), HOST, { ui: 1 });
    const ui = (late[0] as Sync).ui!;
    expect(JSON.stringify(ui)).not.toContain('tok-SECRET3');
    expect(statuses(ui)).toEqual([['pass', 'settled']]);
    // The open page gets the new pass view in a ui-only event.
    const redrawn = opted.filter((e) => e.type === 'ops' && e.ops.length === 0 && e.ui !== undefined);
    expect(JSON.stringify(redrawn.at(-1))).toContain('[redacted]');
    await feed.flush();
    expect(JSON.stringify(saved.at(-1))).not.toContain('tok-SECRET3');
    expect(saved.at(-1)![ref.key]!.pass!.status).toBe('settled');
  });

  // Mutation: the feed is clean once a write starts → close after a failed write writes nothing (red).
  it('a ui state write that fails is written again at close', async () => {
    const saves: UiRecords[] = [];
    let fail = true;
    const feed = new ConversationUiFeed({
      docs: new genui.UiDocs(null),
      view: () => [],
      records: noUiRecords(),
      writable: true,
      save: async (records) => {
        saves.push({ ...records });
        if (fail) throw new Error('ENOSPC');
      },
    });
    const key = `1:0:${'0'.repeat(16)}`;
    feed.storePass(key, { text: 'x', status: 'failed', rounds: 1, model: 'm', at: 1 });
    await vi.advanceTimersByTimeAsync(UI_STORE_DELAY_MS);
    expect(saves).toHaveLength(1);
    fail = false;
    await feed.close();
    expect(saves).toHaveLength(2);
    expect(Object.keys(saves[1]!)).toEqual([key]);
  });

  // Mutation: close does not wait for the write in flight → its failure is never written again (red).
  it('a close during a ui state write that then fails writes again', async () => {
    const saves: UiRecords[] = [];
    let reject!: (error: Error) => void;
    const feed = new ConversationUiFeed({
      docs: new genui.UiDocs(null),
      view: () => [],
      records: noUiRecords(),
      writable: true,
      save: (records) => {
        saves.push({ ...records });
        if (saves.length > 1) return Promise.resolve();
        return new Promise<void>((_resolve, fail) => (reject = fail));
      },
    });
    const key = `1:0:${'0'.repeat(16)}`;
    feed.storePass(key, { text: 'x', status: 'failed', rounds: 1, model: 'm', at: 1 });
    await vi.advanceTimersByTimeAsync(UI_STORE_DELAY_MS);
    expect(saves).toHaveLength(1);
    let done = false;
    const closed = feed.close().then(() => {
      done = true;
    });
    await vi.advanceTimersByTimeAsync(10);
    expect(done).toBe(false);
    reject(new Error('ENOSPC'));
    await closed;
    expect(saves).toHaveLength(2);
    expect(Object.keys(saves[1]!)).toEqual([key]);
  });

  // Mutation: keep the feed after the last page that draws views leaves → red.
  it('the last page that draws views leaving drops the feed; a hold keeps it until released', () => {
    const { conversation, feed } = rig();
    const detachPlain = conversation.attach(() => {}, HOST);
    const detachOpted = conversation.attach(() => {}, HOST, { ui: 1 });
    const release = conversation.holdUi();
    detachOpted();
    expect([conversation.uiOn, feed.closed]).toEqual([true, false]);
    release();
    expect([conversation.uiOn, feed.closed]).toEqual([false, true]);
    detachPlain();
    // A page that asks for views with no feed is a plain page.
    const after: ConversationEvent[] = [];
    conversation.attach((e) => after.push(e), HOST, { ui: 1 });
    expect(after[0]).not.toHaveProperty('ui');
  });
});
