/**
 * The thread of the fake Personal: its live conversation on the app's own event stream, and answers written by rule.
 * A word in the message picks what the answer does; see `fake-personal.ts`. Dev only.
 */

import type { TranscriptEntry, TurnMetric } from '../../src/agent-sessions/types.js';
import { ApiError } from '../../src/api/errors.js';
import { attachmentView } from '../../src/chat/attachment-rule.js';
import { Conversation, type HostView } from '../../src/chat/conversation.js';
import { headLine } from '../../src/chat/personal/result-text.js';
import type { PromptReply } from '../../src/chat/service.js';
import type { ConversationEvent, QueuedMessage, TurnState } from '../../src/chat/types.js';
import { QUEUE_MAX } from '../../src/chat/types.js';
import type { PersonalStore, ThreadPrompt } from '../../src/personal/ports.js';
import type { JobInput, PersonalState } from '../../src/personal/types.js';
import { addDays, dateIn, momentAt } from '../../src/personal/zone-time.js';
import { HOUR, MINUTE, MODEL, job, localText, source, type FakeSession } from './fake-personal-data.js';

const WORD_MS = 35;
const SLOW_MS = 20_000;

export interface ThreadDeps {
  store: PersonalStore;
  sessions: Map<string, FakeSession>;
  zone: () => string;
  /** The turn began or ended, or the live session is another one. */
  moved: () => void;
  notSet: (value: PersonalState['notSet']) => void;
  /** Starts the runs that are due. */
  tick: () => void;
}

/** One call of a tool: `run` changes the records and answers the text of the result. */
interface Step {
  /** Of Personal, or the whole name of a tool of another server. */
  tool: string;
  input: object;
  run: () => string;
  /** A rule of the app stopped the call: the agent ends it as failed. */
  isRefused?: boolean;
}

interface Script {
  steps: Step[];
  answer: string;
  delay?: number;
  fails?: boolean;
  after?: () => void;
}

export class FakeThread {
  /** The live session; null before the first message. */
  liveId: string | null = null;
  turn: TurnState | null = null;
  private conversation: Conversation | null = null;
  private queue: QueuedMessage[] = [];
  private held = false;
  private timer: NodeJS.Timeout | null = null;
  private count = 0;

  constructor(private readonly deps: ThreadDeps) {
    const current = deps.store.currentSession();
    if (current !== null) this.show(current.sessionId);
  }

  private show(sessionId: string): void {
    this.liveId = sessionId;
    const session = this.deps.sessions.get(sessionId)!;
    const at = Date.now();
    this.conversation = new Conversation(
      {
        id: sessionId,
        mode: 'personal',
        title: 'Personal',
        cwd: null,
        modelId: MODEL,
        createdAt: at,
        updatedAt: at,
        hot: true,
        permissionMode: 'ask',
      },
      { needles: () => [] },
    );
    this.conversation.seed(session.entries, session.turns, null, 4_200, true);
  }

  private begin(why: 'first' | 'full'): string {
    this.count += 1;
    const sessionId = `dev-personal-new-${this.count}`;
    const { store, sessions } = this.deps;
    const now = Date.now();
    if (this.liveId !== null) {
      sessions.set(this.liveId, this.body(this.liveId));
      store.endSession(this.liveId, now);
    }
    store.openSession({ sessionId, startedAt: now, why, closedFiles: [], noteIds: [], web: true });
    sessions.set(sessionId, { entries: [], turns: [], about: {} });
    this.show(sessionId);
    return sessionId;
  }

  body(sessionId: string): { entries: TranscriptEntry[]; turns: TurnMetric[]; about: Record<string, string> } {
    const session = this.deps.sessions.get(sessionId) ?? { entries: [], turns: [], about: {} };
    if (sessionId !== this.liveId || this.conversation === null) return session;
    return {
      entries: [...this.conversation.shownEntries()],
      turns: [...this.conversation.turnMetrics()],
      about: session.about,
    };
  }

  private view(): HostView {
    return {
      turn: this.turn,
      interactions: [],
      compaction: null,
      hookRun: null,
      recap: null,
      runs: [],
      live: { helpers: [], agents: [], tasks: [], schedules: [], reports: [], stoppedByYou: [] },
      commands: null,
    };
  }

  watch(sessionId: string, send: (event: ConversationEvent) => void): (() => void) | null {
    if (sessionId !== this.liveId || this.conversation === null) return null;
    return this.conversation.attach(send, this.view());
  }

  /** The live part was deleted, or all of the memory. */
  drop(): void {
    this.stopTimer();
    this.conversation?.gone('deleted');
    this.conversation = null;
    this.liveId = null;
    this.turn = null;
    this.queue = [];
    this.deps.moved();
  }

  prompt(input: ThreadPrompt): { conversationId: string; reply: PromptReply } {
    const isFresh = this.turn === null && input.text.toLowerCase().includes('fresh');
    const conversationId = isFresh ? this.begin('full') : (this.liveId ?? this.begin('first'));
    if (this.turn !== null || this.queue.length > 0) {
      if (this.queue.length >= QUEUE_MAX) {
        throw ApiError.conflict('Five messages wait already. Wait until one was answered.', 'queue-full');
      }
      this.count += 1;
      const row = {
        id: `q${this.count}`,
        text: input.text,
        files: input.attachments?.map(attachmentView) ?? [],
        queuedAt: Date.now(),
        editing: false,
      };
      this.queue.push(row);
      this.queueMoved();
      return { conversationId, reply: { queued: row.id } };
    }
    return { conversationId, reply: { turnId: this.start(conversationId, input) } };
  }

  private start(sessionId: string, input: ThreadPrompt): string {
    const { store, sessions } = this.deps;
    const conversation = this.conversation!;
    const now = Date.now();
    this.count += 1;
    const turnId = `turn-${this.count}`;
    const about = this.aboutWords(input.about);
    if (about !== null) {
      const place = conversation.shownEntries().filter((entry) => entry.kind === 'user').length;
      sessions.get(sessionId)!.about[String(place)] = about;
    }
    store.addSaid({ sessionId, who: 'user', at: now, text: input.text, about });
    store.touchSession(sessionId, now);
    const [kind, id] = input.about?.split(':') ?? [];
    if (kind === 'message' && id !== undefined) store.answerMessage(id, 'answered', now, { reply: input.text });
    this.deps.notSet(null);
    conversation.userPrompt(input.text, input.attachments?.map(attachmentView));
    this.turnTo({ turnId, phase: 'running', startedAt: now, wait: null });
    this.play(turnId, sessionId, scriptOf(input.text, about, this.deps, sessionId));
    return turnId;
  }

  private aboutWords(about: string | null): string | null {
    const [kind, id] = about?.split(':') ?? [];
    if (id === undefined) return null;
    if (kind === 'job') return this.deps.store.job(id)?.title ?? null;
    const message = this.deps.store.message(id);
    return message?.question ?? message?.title ?? null;
  }

  private turnTo(turn: TurnState): void {
    this.turn = turn;
    this.conversation?.turnChanged(turn);
    this.deps.moved();
  }

  private stopTimer(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
  }

  private later(ms: number, run: () => void): void {
    this.timer = setTimeout(run, ms);
    this.timer.unref();
  }

  private line(update: Record<string, unknown>, xai = false): void {
    this.conversation?.applyLine({ xai, update, meta: { agentTimestampMs: Date.now() } });
  }

  private play(turnId: string, sessionId: string, script: Script): void {
    const words = script.answer.split(' ');
    const chunk = (kind: string, text: string): void =>
      this.line({ sessionUpdate: kind, content: { type: 'text', text } });
    const answer = (from: number): void => {
      if (from >= words.length) return this.finish(turnId, sessionId, script);
      chunk('agent_message_chunk', from === 0 ? words[0]! : ` ${words[from]}`);
      this.later(WORD_MS, () => answer(from + 1));
    };
    const step = (index: number): void => {
      const next = script.steps[index];
      if (next === undefined) return answer(0);
      const toolCallId = `${turnId}-${index}`;
      const title = next.tool.includes('__') ? next.tool : `mlx_personal__${next.tool}`;
      const rawInput = { tool_name: title, tool_input: next.input };
      const _meta = { 'x.ai/tool': { name: 'use_tool' } };
      this.line({ sessionUpdate: 'tool_call', toolCallId, title, status: 'in_progress', rawInput, _meta });
      this.later(700, () => {
        const content = [{ type: 'content', content: { type: 'text', text: next.run() } }];
        const status = next.isRefused === true ? 'failed' : 'completed';
        this.line({ sessionUpdate: 'tool_call_update', toolCallId, status, content, _meta });
        this.later(400, () => step(index + 1));
      });
    };
    this.later(500, () => {
      chunk('agent_thought_chunk', 'The user wants a short answer. I look at what I know first.');
      this.later(script.delay ?? 700, () => (script.fails === true ? this.fail(turnId) : step(0)));
    });
  }

  private fail(turnId: string): void {
    this.end(turnId, {
      outcome: 'model-error',
      failure: { code: 'agent-failed', message: 'The agent stopped in the middle of the answer.' },
    });
  }

  private finish(turnId: string, sessionId: string, script: Script): void {
    const now = Date.now();
    this.deps.store.addSaid({ sessionId, who: 'agent', at: now, text: script.answer, about: null });
    this.line(
      {
        sessionUpdate: 'turn_completed',
        prompt_id: turnId,
        stop_reason: 'end_turn',
        elapsed_ms: now - (this.turn?.startedAt ?? now),
        usage: { inputTokens: 4_600, outputTokens: script.answer.length },
      },
      true,
    );
    script.after?.();
    this.end(turnId, { outcome: 'completed' });
  }

  private end(turnId: string, end: Omit<Parameters<Conversation['turnEnded']>[0], 'turnId'>): void {
    this.stopTimer();
    this.turn = null;
    this.conversation?.turnEnded({ turnId, ...end });
    this.held = end.outcome !== 'completed' && this.queue.length > 0;
    if (this.held) this.queueMoved();
    this.deps.moved();
    if (!this.held) this.sendNext();
  }

  private sendNext(): void {
    if (this.turn !== null || this.liveId === null) return;
    const row = this.queue.shift();
    this.held = false;
    if (row === undefined) return;
    this.queueMoved();
    this.start(this.liveId, { text: row.text, pasted: [], about: null });
  }

  private queueMoved(): void {
    this.conversation?.queueChanged({
      items: [...this.queue],
      held: this.held && this.queue.length > 0 ? { why: 'stopped' } : null,
      count: this.queue.length,
    });
  }

  // ---- The chat routes of the live session

  cancel(): void {
    if (this.turn === null) return;
    const { turnId } = this.turn;
    this.stopTimer();
    this.turnTo({ ...this.turn, phase: 'cancelling' });
    this.later(300, () => this.end(turnId, { outcome: 'cancelled' }));
  }

  queueSet(id: string, change: { text?: unknown; editing?: unknown }): void {
    const row = this.queue.find((item) => item.id === id);
    if (row === undefined) throw ApiError.notFound('This message no longer waits.');
    if (typeof change.text === 'string') row.text = change.text;
    row.editing = change.editing === true;
    this.queueMoved();
  }

  queueRemove(id: string | null): void {
    this.queue = id === null ? [] : this.queue.filter((item) => item.id !== id);
    this.queueMoved();
  }

  release(): void {
    this.held = false;
    this.sendNext();
  }
}

/** What an answer does, by the first of these words that is in the message. */
function scriptOf(text: string, about: string | null, deps: ThreadDeps, sessionId: string): Script {
  const { store } = deps;
  const words = text.toLowerCase();
  const has = (...any: string[]): boolean => any.some((word) => words.includes(word));
  const now = Date.now();
  const zone = deps.zone();
  const today = dateIn(now, zone);
  const title = titleOf(text);
  const add = (input: JobInput, state: 'draft' | 'on', nextAt: number | null): string =>
    store.addJob({ ...input, state, by: 'agent', quote: text.slice(0, 200), sessionId, nextAt }).id;

  if (has('notset')) {
    const wish = has('remember') ? 'note' : 'reminder';
    return {
      steps: [],
      answer: wish === 'note' ? 'I will remember it.' : 'I will remind you.',
      after: () => deps.notSet({ sessionId, text, at: Date.now(), wish }),
    };
  }
  if (has('fail')) return { steps: [], answer: '', fails: true };
  if (has('refused')) {
    const note = {
      tool: 'memory_save',
      input: { text: 'Drinks tea in the evening.' },
      run: () => 'PERSONAL_ERROR not-your-words\nThese words are not in a message of the user.',
    };
    const page = { tool: 'mlx_web__web_fetch', input: { url: 'https://news.example/a' }, isRefused: true };
    const refusal =
      "The user elected to avoid running the use_tool tool. The tool was not executed. Please refer to the user's message for next steps.";
    return { steps: [{ ...page, run: () => refusal }, note, note], answer: 'I could not open that page.' };
  }
  if (has('genui')) return { steps: [], answer: VIEW_ANSWER };
  const draft = has('rather') ? store.jobs().findLast((row) => row.state === 'draft') : undefined;
  if (draft !== undefined && draft.kind !== 'reminder') {
    const { id, kind } = draft;
    return {
      steps: [
        {
          tool: kind === 'monitor' ? 'monitor_draft' : 'routine_draft',
          input: { id, task: text },
          run: () => {
            store.patchJob(id, { task: `${draft.task}\n${text}` });
            return headLine({ kind: 'draft', job: kind, id });
          },
        },
      ],
      answer: 'I changed it. Turn it on when it looks right.',
    };
  }
  if (has('remind')) {
    const at = has('minute') ? now + MINUTE : momentAt(addDays(today, 1), '09:00', zone);
    const { time } = { time: localText(at, zone).slice(11) };
    return {
      steps: [
        {
          tool: 'reminder_set',
          input: { title, time },
          run: () => {
            const id = add(job({ kind: 'reminder', title, plan: { type: 'once', at } }), 'on', at);
            return headLine({ kind: 'reminder', id, at: localText(at, zone) });
          },
        },
      ],
      answer: has('minute') ? `I tell you at ${time}.` : `I tell you tomorrow at ${time}.`,
    };
  }
  if (has('watch', 'tell me when')) {
    const target = { type: 'page', url: 'https://shop.example/cards/aurora-70', lookFor: null } as const;
    return {
      steps: [
        {
          tool: 'monitor_draft',
          input: { title, look_at: target.url },
          run: () => {
            const plan = { type: 'every', minutes: 60 } as const;
            const id = add(job({ kind: 'monitor', title, task: text, plan, target }), 'draft', null);
            return headLine({ kind: 'draft', job: 'monitor', id });
          },
        },
      ],
      answer: 'Here it is. I start to look when you turn it on.',
    };
  }
  if (has('background', 'compare')) {
    const isAsked = has('ask first');
    return {
      steps: [
        {
          tool: 'task_start',
          input: { title, reads: 'web' },
          run: () => {
            const plan = { type: 'once', at: 0 } as const;
            const input = job({ kind: 'task', title, task: text, reads: 'web', plan });
            if (isAsked) return headLine({ kind: 'draft', job: 'task', id: add(input, 'draft', null) });
            const id = add(input, 'on', Date.now());
            deps.tick();
            return headLine({ kind: 'task', id, at: null });
          },
        },
      ],
      answer: isAsked ? 'Turn it on when it looks right.' : 'I started. You get a message when it is done.',
    };
  }
  if (has('every')) {
    return {
      steps: [
        {
          tool: 'routine_draft',
          input: { title, repeat: 'every friday', time: '08:00' },
          run: () => {
            const plan = { type: 'week', days: ['fri'], time: '08:00', every: 1, from: today } as const;
            const input = job({ kind: 'routine', title, task: text, reads: 'web', plan: { ...plan, days: ['fri'] } });
            return headLine({ kind: 'draft', job: 'routine', id: add(input, 'draft', null) });
          },
        },
      ],
      answer: 'Here it is. Turn it on when it looks right.',
    };
  }
  if (has('forget')) {
    const note = store.notes().at(-1);
    if (note !== undefined) {
      return {
        steps: [
          {
            tool: 'memory_forget',
            input: { id: note.id },
            run: () =>
              headLine({ kind: 'forgotten', id: note.id, change: store.forgetNote(note.id, 'agent')?.id ?? 0 }),
          },
        ],
        answer: 'That is gone. You can bring it back on the Memory page.',
      };
    }
  }
  if (has('remember', 'always', 'never', 'i am', "i'm", 'my name')) {
    return {
      steps: [
        {
          tool: 'memory_save',
          input: { text },
          run: () => {
            const kind = has('always', 'never') ? 'rule' : 'fact';
            const made = store.addNote({ kind, text, quote: text, sessionId, expiresAt: null }, 'agent');
            return headLine({ kind: 'saved', id: made.note.id, change: made.change.id });
          },
        },
      ],
      answer: 'I keep that in mind.',
    };
  }
  const found = store.searchNotes(text, 5);
  return {
    ...(has('slow') ? { delay: SLOW_MS } : {}),
    steps: [
      {
        tool: 'memory_search',
        input: { query: text.slice(0, 60) },
        run: () => headLine({ kind: 'found', notes: found.length, talks: store.searchSaid(text, 5).length }),
      },
    ],
    answer:
      about === null
        ? 'This is what I know:\n\n- Your dentist appointment is the next thing today.\n- The graphics card is back at its list price.\n\nShall I do something about one of them?'
        : `About "${about}": I took your answer over. You find it at the job, and the next run knows it.`,
  };
}

/** What a model can write in Personal too. Chat draws a view of it, Personal shows the code. */
const VIEW_ANSWER = [
  'The two cards in numbers:',
  '```ui',
  '<Card title="Graphics cards">',
  '  <KeyValue>',
  '    <Item label="Aurora 70">899 €</Item>',
  '    <Item label="Aurora 80">1,199 €</Item>',
  '  </KeyValue>',
  '  <Button send="Watch the price of the Aurora 70">Watch the price</Button>',
  '</Card>',
  '```',
  'The smaller one is back at its list price.',
].join('\n');

function titleOf(text: string): string {
  const line = text.split('\n')[0]!.trim();
  const short = line.length > 48 ? `${line.slice(0, 47).trimEnd()}…` : line;
  return short.charAt(0).toUpperCase() + short.slice(1);
}

/** Pages a fake run says that it read. */
export const RUN_PAGES = [
  source('What the makers say', 'https://journal.example/makers'),
  source('A test of three months', 'https://tests.example/three-months'),
];

export const RUN_MS = 12_000;
export const LONG_RUN_MS = HOUR / 3;
