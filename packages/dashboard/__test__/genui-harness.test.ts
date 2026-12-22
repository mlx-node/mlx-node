/**
 * The harness's "genui" answer through the real service, the scripted fake agent and the real engine, on a page that
 * draws views: two inline fences settle, and the marker fails (the fake engine has no `/v1/messages`) and its failure
 * is stored. An Option's message carries the hidden note to the agent; a queued Fix whose words change does not. A fork
 * past its soft deadline gives its copy the view state. A temp folder; the fake agent's chunks run with no delay.
 */

import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { UI_NOTE_MARKER } from '../src/chat/attachment-rule.js';
import { QUEUE_MAX, type ConversationEvent } from '../src/chat/types.js';
import { UI_NOTE_NAME } from '../src/chat/ui/note.js';
import { UI_FIX_TEXT } from '../src/chat/ui/prompt.js';
import type { GenuiModule, UiEntry } from '../src/chat/ui/types.js';
import { fakeService, INFERENCE_TOKEN, until, type FakeService, type Json } from './helpers/chat-fake.js';

type Sync = Extract<ConversationEvent, { type: 'sync' }>;

/** The harness scenes with no wait between chunks. */
function fast(scenario: Json): void {
  for (const prompt of scenario.prompts as Json[]) {
    if (typeof prompt.match !== 'string' || !prompt.match.startsWith('genui')) continue;
    for (const step of prompt.steps as Json[]) if (step.delayMs !== undefined) step.delayMs = 0;
  }
}

function statuses(entries: readonly UiEntry[]): string[][] {
  return entries.flatMap((e) => e.fences.map((f) => [f.meta.kind, f.meta.status]));
}

const loadGenui = (): Promise<GenuiModule> => import('@mlx-node/genui') as Promise<GenuiModule>;

const prompts = (fake: FakeService): Json[] => fake.sent().filter((m) => m.method === 'session/prompt');

/** A prompt `hold-on` whose answer waits for the file `go`. */
function holdScene(scenario: Json, go: string): void {
  fast(scenario);
  (scenario.prompts as Json[]).unshift({
    match: 'hold-on',
    steps: [{ holdOn: go }, { text: 'Held.' }, { end: { stopReason: 'end_turn' } }],
  });
}

const turnsEnded = (events: readonly ConversationEvent[]): number =>
  events.filter((e) => e.type === 'turn' && e.turn === null).length;

/** The first `sync` of a new page of the conversation: the trees it draws. */
async function trees(fake: FakeService, id: string): Promise<UiEntry[]> {
  const later: ConversationEvent[] = [];
  const off = fake.service.watchConversation(id, (event) => later.push(event), 'local', 1);
  await until(() => later.length > 0);
  off();
  return (later[0] as Sync).ui!;
}

describe('the genui harness scene', () => {
  // Mutation: no UI feed for a page that asked (`ui: 1` dropped on the way) → no trees (red).
  it('draws two settled fences and a failed marker, and stores the failure and the sent mark', async () => {
    const fake = fakeService('chat-harness', { mutate: fast, genui: loadGenui });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      const failed = (): boolean =>
        events.some(
          (e) =>
            e.type === 'ops' &&
            (e.ui ?? []).some((op) => op.op === 'fence' && op.meta.kind === 'pass' && op.meta.status === 'failed'),
        );
      await until(() => events.some((e) => e.type === 'turn' && e.turn === null) && failed(), 10_000);
      expect((events[0] as Sync).ui).toBeDefined();

      const later: ConversationEvent[] = [];
      const offLater = fake.service.watchConversation(id, (event) => later.push(event), 'local', 1);
      await until(() => later.length > 0);
      const trees = (later[0] as Sync).ui!;
      expect(statuses(trees)).toEqual([
        ['inline', 'settled'],
        ['inline', 'settled'],
        ['pass', 'failed'],
      ]);
      offLater();

      // The Train option of the second fence sends its words: a fence with no State has no note, only the mark.
      const choice = trees[0]!.fences[1]!;
      const option = choice.nodes.find((n) => n.tag === 'Option' && n.text === 'Train')!;
      const uiEvent = { entry: trees[0]!.e, ordinal: 1, key: choice.meta.key!, node: option.id, kind: 'send' as const };
      await fake.service.prompt(id, 'Show me train times.', [], undefined, undefined, false, uiEvent);
      await until(() => prompts(fake).length === 2);
      expect((prompts(fake)[1]!.params as Json).prompt).toEqual([{ type: 'text', text: 'Show me train times.' }]);
      await until(() => events.some((e) => e.type === 'ops' && (e.ui ?? []).some((op) => op.op === 'live')));
      off();

      await fake.service.close();
      const file = JSON.parse(readFileSync(join(fake.paths.uiState, `${id}.json`), 'utf8')) as Json;
      const records = Object.values(file.fences as Json) as Json[];
      expect(records.some((r) => (r.pass as Json | undefined)?.status === 'failed')).toBe(true);
      expect(records.some((r) => Array.isArray(r.sent) && (r.sent as string[]).includes(option.id))).toBe(true);
    } finally {
      await fake.close();
    }
  });

  // Mutation: the note left off the prompt (or after the model note) → the model never reads the errors (red).
  it('Fix on the broken view sends the visible words and the note with its errors', async () => {
    const fake = fakeService('chat-harness', { mutate: fast, genui: loadGenui });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui-broken' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      await until(() => events.some((e) => e.type === 'turn' && e.turn === null), 10_000);
      const later: ConversationEvent[] = [];
      const offLater = fake.service.watchConversation(id, (event) => later.push(event), 'local', 1);
      await until(() => later.length > 0);
      const fence = (later[0] as Sync).ui![0]!.fences[0]!;
      // Nothing draws, so the clients show the code panel and Fix.
      expect(fence.meta.status).toBe('broken');
      expect(fence.meta.errors.length).toBeGreaterThan(0);
      offLater();
      const uiEvent = {
        entry: (later[0] as Sync).ui![0]!.e,
        ordinal: 0,
        key: fence.meta.key!,
        node: '',
        kind: 'fix' as const,
      };
      await fake.service.prompt(id, UI_FIX_TEXT, [], undefined, undefined, false, uiEvent);
      await until(() => prompts(fake).length === 2);
      const blocks = (prompts(fake)[1]!.params as Json).prompt as Json[];
      expect(blocks[0]).toEqual({ type: 'text', text: UI_FIX_TEXT });
      const note = blocks.find((b) => (b.resource as Json | undefined)?.uri === `file:///attached/${UI_NOTE_NAME}`);
      const text = (note!.resource as Json).text as string;
      expect(text.startsWith(`${UI_NOTE_MARKER}\n`)).toBe(true);
      expect(text).toContain('- line 2, column 3, syntax:');
      // A stale key marks nothing and sends no note; the words still go.
      await until(() => events.filter((e) => e.type === 'turn' && e.turn === null).length === 2, 10_000);
      await fake.service.prompt(id, 'again', [], undefined, undefined, false, {
        ...uiEvent,
        key: '1:0:0000000000000000',
      });
      await until(() => prompts(fake).length === 3);
      expect((prompts(fake)[2]!.params as Json).prompt).toEqual([{ type: 'text', text: 'again' }]);
      off();
    } finally {
      await fake.close();
    }
  });

  // Mutation: a row's new words keep its ui note → the agent reads the old repair note the person replaced (red).
  it('a queued Fix whose words the person changes goes with no note', async () => {
    const gateDir = mkdtempSync(join(tmpdir(), 'mlx-genui-queue-'));
    const go = join(gateDir, 'go');
    const fake = fakeService('chat-harness', { mutate: (scenario) => holdScene(scenario, go), genui: loadGenui });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui-broken' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      await until(() => turnsEnded(events) === 1, 10_000);
      const entry = (await trees(fake, id))[0]!;
      const uiEvent = { entry: entry.e, ordinal: 0, key: entry.fences[0]!.meta.key!, node: '', kind: 'fix' as const };
      await fake.service.prompt(id, 'hold-on');
      await until(() => prompts(fake).length === 2);
      const reply = await fake.service.prompt(id, UI_FIX_TEXT, [], undefined, 'queue', false, uiEvent);
      expect(reply).toHaveProperty('queued');
      await fake.service.queueEdit(id, (reply as { queued: string }).queued, { text: 'What is the weather in Kyoto?' });
      writeFileSync(go, '');
      await until(() => prompts(fake).length === 3, 10_000);
      expect((prompts(fake)[2]!.params as Json).prompt).toEqual([
        { type: 'text', text: 'What is the weather in Kyoto?' },
      ]);
      off();
    } finally {
      await fake.close();
      rmSync(gateDir, { recursive: true, force: true });
    }
  });

  // Mutation: the rewind keeps the notes of rows from the views it cuts → the agent reads the removed answer (red).
  it('a Fix queued while a rewind runs loses its note when the rewind cuts its view; the words still go', async () => {
    const gateDir = mkdtempSync(join(tmpdir(), 'mlx-genui-rewind-'));
    const go = join(gateDir, 'go');
    const fake = fakeService('chat-harness', {
      mutate: (scenario) => {
        fast(scenario);
        scenario.rewind = { holdOn: go };
      },
      genui: loadGenui,
    });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui-broken' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      await until(() => turnsEnded(events) === 1, 10_000);
      const entry = (await trees(fake, id))[0]!;
      const uiEvent = { entry: entry.e, ordinal: 0, key: entry.fences[0]!.meta.key!, node: '', kind: 'fix' as const };
      const first = (events[0] as Sync).entries[0]!;
      const plan = await fake.service.rewindPlan(id, 0, first.ts);
      await fake.service.rewind(id, { token: plan.token, mode: 'conversation' });
      const reply = await fake.service.prompt(id, UI_FIX_TEXT, [], undefined, 'queue', false, uiEvent);
      expect(reply).toHaveProperty('queued');
      writeFileSync(go, '');
      await until(() => prompts(fake).length === 2, 10_000);
      const blocks = (prompts(fake)[1]!.params as Json).prompt as Json[];
      expect(blocks[0]).toEqual({ type: 'text', text: UI_FIX_TEXT });
      expect(blocks.some((b) => (b.resource as Json | undefined)?.uri === `file:///attached/${UI_NOTE_NAME}`)).toBe(
        false,
      );
      off();
    } finally {
      await fake.close();
      rmSync(gateDir, { recursive: true, force: true });
    }
  });

  // Mutation: the sent mark goes before the queue's room is checked → a refused Option reads as sent (red).
  it('an Option refused by a full queue leaves no sent mark', async () => {
    const gateDir = mkdtempSync(join(tmpdir(), 'mlx-genui-full-'));
    const go = join(gateDir, 'go');
    const fake = fakeService('chat-harness', { mutate: (scenario) => holdScene(scenario, go), genui: loadGenui });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      await until(() => turnsEnded(events) === 1, 10_000);
      const entry = (await trees(fake, id))[0]!;
      const choice = entry.fences[1]!;
      const option = choice.nodes.find((n) => n.tag === 'Option' && n.text === 'Train')!;
      const uiEvent = { entry: entry.e, ordinal: 1, key: choice.meta.key!, node: option.id, kind: 'send' as const };
      await fake.service.prompt(id, 'hold-on');
      await until(() => prompts(fake).length === 2);
      for (let i = 1; i <= QUEUE_MAX; i++) await fake.service.prompt(id, `row ${i}`, [], undefined, 'queue');
      const sentOps = (): number =>
        events.filter(
          (e) => e.type === 'ops' && (e.ui ?? []).some((op) => op.op === 'live' && op.live.sent.includes(option.id)),
        ).length;
      expect(sentOps()).toBe(0);
      await expect(
        fake.service.prompt(id, 'Show me train times.', [], undefined, 'queue', false, uiEvent),
      ).rejects.toMatchObject({ reason: 'queue-full' });
      expect(sentOps()).toBe(0);
      off();
      await fake.service.close();
      const file = join(fake.paths.uiState, `${id}.json`);
      const records = existsSync(file)
        ? (Object.values(JSON.parse(readFileSync(file, 'utf8')).fences as Json) as Json[])
        : [];
      expect(records.some((r) => Array.isArray(r.sent) && (r.sent as string[]).includes(option.id))).toBe(false);
    } finally {
      writeFileSync(go, '');
      await fake.close();
      rmSync(gateDir, { recursive: true, force: true });
    }
  });

  // Mutation: Send now takes a queued Fix → only its words go into the answer and its note is lost (red).
  it('Send now refuses a queued Fix in Work: it stays queued and later goes as its own turn with its note', async () => {
    const gateDir = mkdtempSync(join(tmpdir(), 'mlx-genui-steer-'));
    const go = join(gateDir, 'go');
    const fake = fakeService('chat-harness', {
      mutate: (scenario) => {
        holdScene(scenario, go);
        // Work answers come from the scene's own list.
        const work = (scenario.work as Json).prompts as Json[];
        const scenes = (scenario.prompts as Json[]).filter((p) => p.match === 'genui-broken' || p.match === 'hold-on');
        work.unshift(...scenes);
      },
      genui: loadGenui,
    });
    const project = join(fake.root, 'home', 'code', 'app');
    mkdirSync(project, { recursive: true });
    try {
      const { conversation } = await fake.service.create({ mode: 'work', text: 'genui-broken', cwd: project });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      // The answer may end before the page's `sync`.
      const ended = (): boolean => {
        const sync = events[0] as Sync | undefined;
        return turnsEnded(events) === 1 || (sync?.turn === null && sync.entries.some((e) => e.kind === 'assistant'));
      };
      await until(ended, 10_000);
      const entry = (await trees(fake, id))[0]!;
      const uiEvent = { entry: entry.e, ordinal: 0, key: entry.fences[0]!.meta.key!, node: '', kind: 'fix' as const };
      await fake.service.prompt(id, 'hold-on', [], false);
      await until(() => prompts(fake).length === 2);
      const row = (await fake.service.prompt(id, UI_FIX_TEXT, [], false, 'queue', false, uiEvent)) as {
        queued: string;
      };
      const typed = (await fake.service.prompt(id, 'and the prices', [], false, 'queue')) as { queued: string };
      const queue = (): Json[] => {
        const last = events.findLast((e) => e.type === 'queue' || (e.type === 'sync' && e.queue !== undefined));
        return ((last as Json | undefined)?.queue as Json | undefined)?.items as Json[];
      };
      await until(() => queue()?.length === 2);
      expect(queue().map((item) => item.view)).toEqual([true, undefined]);
      await expect(fake.service.queueSend(id, row.queued)).rejects.toMatchObject({ reason: 'steer-view' });
      expect(fake.sent().some((m) => m.method === '_x.ai/interject')).toBe(false);
      expect(queue().map((item) => item.id)).toEqual([row.queued, typed.queued]);
      // Once the answer ends, the Fix goes as its own turn with its note.
      writeFileSync(go, '');
      await until(() => prompts(fake).length === 3, 10_000);
      const blocks = (prompts(fake)[2]!.params as Json).prompt as Json[];
      expect(blocks.some((b) => (b.resource as Json | undefined)?.uri === `file:///attached/${UI_NOTE_NAME}`)).toBe(
        true,
      );
      off();
    } finally {
      writeFileSync(go, '');
      await fake.close();
      rmSync(gateDir, { recursive: true, force: true });
    }
  });

  // Mutation: Try again on a settled marker is queued → the pass runs again and its failure replaces the good view (red).
  it('Try again on a marker that already drew is refused as stale, and its stored view stays', async () => {
    const fake = fakeService('chat-harness', { mutate: fast, genui: loadGenui });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      const failed = (): boolean =>
        events.some(
          (e) =>
            e.type === 'ops' &&
            (e.ui ?? []).some((op) => op.op === 'fence' && op.meta.kind === 'pass' && op.meta.status === 'failed'),
        );
      await until(() => turnsEnded(events) === 1 && failed(), 10_000);
      off();
      await fake.service.close();
      const file = join(fake.paths.uiState, `${id}.json`);
      const state = JSON.parse(readFileSync(file, 'utf8')) as { v: number; fences: Record<string, Json> };
      const marker = Object.values(state.fences).find((r) => r.pass !== undefined)!;
      const drawn = '```ui\n<Card title="Trains">\n  <Stat label="Kyoto" value={3}/>\n</Card>\n```\n';
      marker.pass = { text: drawn, status: 'settled', rounds: 1, model: 'qwen3.5-4b', at: 1 };
      writeFileSync(file, JSON.stringify(state));

      const svc = fake.restart();
      const fences = (await trees({ ...fake, service: svc }, id)).flatMap((e) =>
        e.fences.map((f) => ({ entry: e.e, ordinal: f.f, meta: f.meta })),
      );
      const pass = fences.find((f) => f.meta.kind === 'pass')!;
      expect(pass.meta.status).toBe('settled');
      await expect(
        svc.uiPass(id, { entry: pass.entry, ordinal: pass.ordinal, key: pass.meta.key! }),
      ).rejects.toMatchObject({
        reason: 'ui-stale',
      });
      await svc.close();
      const after = JSON.parse(readFileSync(file, 'utf8')) as { fences: Record<string, Json> };
      expect((after.fences[marker.key as string]!.pass as Json).status).toBe('settled');
    } finally {
      await fake.close();
    }
  });

  // Mutation: the stored pass text goes to the engine as the file holds it → the key is in the view (red).
  it('a stored pass result that holds a key is drawn redacted after a restart', async () => {
    const fake = fakeService('chat-harness', { mutate: fast, genui: loadGenui });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      await until(() => turnsEnded(events) === 1, 10_000);
      off();
      await fake.service.close();
      const file = join(fake.paths.uiState, `${id}.json`);
      const state = JSON.parse(readFileSync(file, 'utf8')) as { v: number; fences: Record<string, Json> };
      const marker = Object.values(state.fences).find((r) => r.pass !== undefined)!;
      const drawn = `\`\`\`ui\n<Card title="Key">\n  <Badge>${INFERENCE_TOKEN}</Badge>\n</Card>\n\`\`\`\n`;
      marker.pass = { text: drawn, status: 'settled', rounds: 1, model: 'qwen3.5-4b', at: 1 };
      writeFileSync(file, JSON.stringify(state));

      const svc = fake.restart();
      // A page that draws no views reads the keys first.
      const plain: ConversationEvent[] = [];
      const offPlain = svc.watchConversation(id, (event) => plain.push(event), 'local');
      await until(() => plain.length > 0);
      const ui = await trees({ ...fake, service: svc }, id);
      offPlain();
      expect(statuses(ui)).toContainEqual(['pass', 'settled']);
      expect(JSON.stringify(ui)).toContain('[redacted]');
      expect(JSON.stringify(ui)).not.toContain(INFERENCE_TOKEN);
      await svc.close();
    } finally {
      await fake.close();
    }
  });

  // Mutation: no runner kick when a fork ends → the pass queued during the fork never runs (red).
  it('Try again pressed while a fork runs starts the pass once the fork ends', async () => {
    const gateDir = mkdtempSync(join(tmpdir(), 'mlx-genui-fork-'));
    const go = join(gateDir, 'go');
    const fake = fakeService('chat-harness', {
      mutate: (scenario) => {
        fast(scenario);
        scenario.fork = { holdReplyOn: go };
      },
      genui: loadGenui,
    });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      const failures = (): number =>
        events.filter(
          (e) =>
            e.type === 'ops' &&
            (e.ui ?? []).some((op) => op.op === 'fence' && op.meta.kind === 'pass' && op.meta.status === 'failed'),
        ).length;
      await until(() => turnsEnded(events) === 1 && failures() > 0, 10_000);
      const fences = (await trees(fake, id)).flatMap((e) =>
        e.fences.map((f) => ({ entry: e.e, ordinal: f.f, meta: f.meta })),
      );
      const marker = fences.find((f) => f.meta.kind === 'pass')!;
      const ref = { entry: marker.entry, ordinal: marker.ordinal, key: marker.meta.key! };

      const forked = fake.service.fork(id);
      await until(() => fake.sent().some((m) => m.method === '_x.ai/session/fork'));
      const before = failures();
      await fake.service.uiPass(id, ref);
      writeFileSync(go, '');
      await forked;
      await until(() => failures() > before, 5_000);
      off();
    } finally {
      await fake.close();
      rmSync(gateDir, { recursive: true, force: true });
    }
  });

  // Mutation: the late copy lands with no ui write → its file never shows (red).
  it('a fork past its soft deadline gives the copy the view state, read before the source could go', async () => {
    const gateDir = mkdtempSync(join(tmpdir(), 'mlx-genui-fork-'));
    const go = join(gateDir, 'go');
    const fake = fakeService('chat-harness', {
      timings: { forkMs: 50 },
      mutate: (scenario) => {
        fast(scenario);
        scenario.fork = { holdReplyOn: go };
      },
      genui: loadGenui,
    });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'genui' });
      const id = conversation.id;
      const events: ConversationEvent[] = [];
      const off = fake.service.watchConversation(id, (event) => events.push(event), 'local', 1);
      const failed = (): boolean =>
        events.some(
          (e) =>
            e.type === 'ops' &&
            (e.ui ?? []).some((op) => op.op === 'fence' && op.meta.kind === 'pass' && op.meta.status === 'failed'),
        );
      await until(() => turnsEnded(events) === 1 && failed(), 10_000);
      await expect(fake.service.fork(id)).rejects.toMatchObject({ reason: 'agent-slow' });
      off();
      await fake.service.delete(id);
      writeFileSync(go, '');
      const copy = [...fake.reader.scan().sessions.keys()].find((sid) => sid !== id)!;
      expect(copy).toBeDefined();
      const file = join(fake.paths.uiState, `${copy}.json`);
      await until(() => existsSync(file), 5_000);
      const records = Object.values(JSON.parse(readFileSync(file, 'utf8')).fences as Json) as Json[];
      expect(records.some((r) => (r.pass as Json | undefined)?.status === 'failed')).toBe(true);
    } finally {
      await fake.close();
      rmSync(gateDir, { recursive: true, force: true });
    }
  }, 30_000);
});
