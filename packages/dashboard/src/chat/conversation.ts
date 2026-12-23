/**
 * One conversation's event stream: the transcript reducer (seeded from disk, then fed live lines), the redacted view
 * every attached page has been sent, each page's `seq`, and the 33 ms op batching. Every string bound for the page
 * passes the redactor; an open text entry holds back its last characters so a secret split over two chunks is still
 * caught.
 *
 * A page that asks for the generated UI (`ui: 1`) gets the trees of the UI feed: a `sync` with `ui`, `ops` and `runs`
 * with `ui`, and ui-only `ops` events (no transcript op). Any other page gets the same events without `ui` and never a
 * ui-only one, so its `seq` moves exactly as it would with no UI at all.
 */

import { mergeRunState, type RunState } from '../agent-sessions/run-state.js';
import { TranscriptReducer, type UpdateLine } from '../agent-sessions/transcript.js';
import type { TranscriptEntry, TurnMetric } from '../agent-sessions/types.js';
import { readPdfCallId } from './agent/pdf-tool.js';
import { shownCut } from './agent/permissions.js';
import { heldImages, type UserAttachment } from './attachment-rule.js';
import {
  needleList,
  redactCutText,
  redactDeep,
  redactEntry,
  redactText,
  redactTitle,
  StreamRedactor,
} from './redact.js';
import type {
  AgentDoing,
  CommandView,
  CompactionState,
  CompactOutcome,
  HookRunState,
  PermissionMark,
  ConversationEvent,
  ConversationInfo,
  ConversationNotice,
  Interaction,
  LiveActivity,
  LoginEnd,
  QueueState,
  RecapEnd,
  RecapState,
  RetryLive,
  RewindEnd,
  RewindEndMark,
  RunView,
  TaskEvent,
  TranscriptOp,
  TurnEnd,
  TurnState,
} from './types.js';
import type { UiFeed } from './ui/feed.js';
import type { UiEntry, UiOp } from './ui/types.js';

export const CHAT_FLUSH_MS = 33;
/** Permission marks that keep their card text; older ones keep only the metadata. */
export const MARK_CARDS_KEPT = 200;
/** A command's words and hint as the list shows them: one line, cut at this many characters. */
export const COMMAND_TEXT_MAX = 80;
/** Sign-in ends a conversation keeps; older ones go. */
export const LOGIN_ENDS_KEPT = 50;

export type ConversationSink = (event: ConversationEvent) => void;

/** One attached page: its own `seq`, and whether it draws the generated UI. */
interface SinkState {
  seq: number;
  ui: 0 | 1;
}

export interface ConversationDeps {
  /** Redaction needles: provider keys (current and retired) and the inference token. */
  needles: () => string[];
  flushMs?: number;
  /** Work: the folder is one the app made for a conversation started without a folder. */
  noFolder?: (cwd: string) => boolean;
  /** Decoded byte length of a sidecar `use_tool` browser screenshot for `callId`, or null when absent. */
  shotBytes?: (callId: string) => number | null;
}

/** The live state the host owns, read when a page attaches. */
export interface HostView {
  turn: TurnState | null;
  interactions: Interaction[];
  compaction: CompactionState | null;
  /** The agent waits on a batch of hooks; null while it does not. */
  hookRun: HookRunState | null;
  /** A recap the user asked for is being written; null while none is. */
  recap: RecapState | null;
  runs: RunView[];
  live: LiveActivity;
  /** The loaded session's commands; null while it holds no list. */
  commands: CommandView[] | null;
}

interface Base {
  reducer: TranscriptReducer;
  /** The disk entries the reducer was seeded with (the Chat address ledger is built from them on load). */
  disk: TranscriptEntry[];
  view: TranscriptEntry[];
  turns: TurnMetric[];
  transcriptError: string | null;
  /** The conversation's current context in tokens, as the page was sent it; null while unknown. */
  contextUsed: number | null;
  /** `contextUsed` is the agent's count at an answer's end, in this load or as the context record kept it. */
  measured: boolean;
}

/** A monitor's output: a key cut in two by the host's cut no longer matches, so a cut end that could start one goes. */
function redactEvent(event: TaskEvent, needles: readonly string[]): TaskEvent {
  if (event.cut !== true) return { at: event.at, text: redactText(event.text, needles) };
  return { at: event.at, text: `${redactCutText(event.text.slice(0, -1), needles)}…`, cut: true };
}

/** What a helper does now: a tool call's title is agent text cut to length, so it is redacted as a cut title. */
function redactDoing(now: AgentDoing | null, needles: readonly string[]): AgentDoing | null {
  if (now === null) return null;
  return now.kind === 'tool' ? { kind: 'tool', title: redactTitle(now.title, needles) } : { ...now };
}

function liveCopy(live: LiveActivity, needles: readonly string[]): LiveActivity {
  return {
    helpers: live.helpers.map((h) => ({ ...h, now: redactDoing(h.now, needles) })),
    agents: live.agents.map((a) => ({ ...a, attempts: [...a.attempts] })),
    tasks: live.tasks.map((t) => ({
      ...t,
      recent: t.recent.map((event) => redactEvent(event, needles)),
    })),
    schedules: live.schedules.map((schedule) => ({ ...schedule })),
    reports: live.reports.map((report) => ({
      wakeTs: report.wakeTs,
      monitors: report.monitors.map((m) => ({ id: m.id, description: redactText(m.description, needles) })),
    })),
    stoppedByYou: [...live.stoppedByYou],
  };
}

/** The text up to its first line break. */
function firstLine(text: string): string {
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code === 0x0a || code === 0x0d) return text.slice(0, i);
  }
  return text;
}

/** Agent text of the command list as the page may draw it: a name with a key in it is dropped. */
function shownCommands(commands: readonly CommandView[], needles: readonly string[]): CommandView[] {
  const out: CommandView[] = [];
  for (const row of commands) {
    if (redactText(row.name, needles) !== row.name) continue;
    out.push({
      name: row.name,
      kind: row.kind,
      description: shownCut(firstLine(row.description), COMMAND_TEXT_MAX, needles),
      hint: row.hint === null ? null : shownCut(firstLine(row.hint), COMMAND_TEXT_MAX, needles),
    });
  }
  return out;
}

function isText(entry: TranscriptEntry): entry is Extract<TranscriptEntry, { kind: 'assistant' | 'thinking' }> {
  return entry.kind === 'assistant' || entry.kind === 'thinking';
}

export class Conversation {
  info: ConversationInfo;
  private readonly deps: ConversationDeps;
  private readonly flushMs: number;
  /** The `seq` of a page that draws no UI: it counts every numbered event but the ui-only ones. */
  private seq = 0;
  private readonly sinks = new Map<ConversationSink, SinkState>();
  /** The generated UI, while a page that draws it is attached or a pass or an input holds it. */
  private uiFeed: UiFeed | null = null;
  private uiHolds = 0;
  private base: Base | null = null;
  private version = 0;
  private readonly open = new Map<number, StreamRedactor>();
  /** The needles the open redactors were built with. */
  private openNeedles: readonly string[] = [];
  private queue: TranscriptOp[] = [];
  /** A page that attaches after a turn ended still gets how it ended. */
  private lastEnd: TurnEnd | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  readonly notices: ConversationNotice[] = [];
  /** The sign-in fills of this app run refused with 1Password's SDK switch off, oldest first. */
  private loginEnds: LoginEnd[] = [];
  private closed = false;
  private marks: PermissionMark[] = [];
  /** Marks that hold card text, and the index from which the oldest of them is looked for. */
  private cards = 0;
  private cardFrom = 0;
  /** The permission history file was read (or the conversation is new in this app run). */
  marksLoaded = false;
  /** The queued messages as the host holds them, redacted only on the way out (a key can become known later). */
  private queued: QueueState = { items: [], held: null, count: 0 };
  /** The last rewind end of this app run, numbered from 1. */
  private lastRewind: RewindEndMark | null = null;
  /** The running answer's last retry episode the pages were last sent (redacted), or null. */
  private retryShown: RetryLive | null = null;
  /** The view index and text of the prompt the user typed last in this base; null after a reseed. */
  private typed: { index: number; text: string } | null = null;
  /** The view indices of prompts whose turn ended before they went to the agent: no rewind or fork point. */
  private unsent = new Set<number>();

  constructor(info: ConversationInfo, deps: ConversationDeps) {
    this.info = { ...info };
    this.deps = deps;
    this.flushMs = deps.flushMs ?? CHAT_FLUSH_MS;
  }

  get listeners(): number {
    return this.sinks.size;
  }

  /** Changes when the base is replaced and when the user adds to it (a prompt, a model switch). */
  get baseVersion(): number {
    return this.version;
  }

  hasBase(): boolean {
    return this.base !== null;
  }

  /** What the user messages of the current base carry, live ones included. */
  userAttachments(): UserAttachment[] {
    const out: UserAttachment[] = [];
    for (const entry of this.base?.view ?? []) {
      if (entry.kind === 'user' && entry.attachments !== undefined) out.push(...entry.attachments);
    }
    return out;
  }

  /** The message that sent the PDF `id` to the PDF tool: its text and the PDF's name; null when none did. */
  toolPdf(id: string): { text: string; name: string } | null {
    for (const entry of this.base?.view ?? []) {
      if (entry.kind !== 'user' || entry.attachments === undefined) continue;
      for (const item of entry.attachments) {
        if (item.kind === 'pdf' && item.way === 'tool' && item.id === id) return { text: entry.text, name: item.name };
      }
    }
    return null;
  }

  /**
   * Whether a `workflow` call of the model that starts `read-pdf` by name named the PDF `id` after the message that
   * sent it, whatever the answer to the call; null when no message sent it.
   */
  pdfCalled(id: string): boolean | null {
    let sent = false;
    for (const entry of this.base?.view ?? []) {
      if (entry.kind === 'user' && entry.attachments?.some((a) => a.kind === 'pdf' && a.id === id) === true)
        sent = true;
      else if (sent && entry.kind === 'tool' && readPdfCallId(entry.name, entry.input) === id) return true;
    }
    return sent ? false : null;
  }

  /** The images the current base holds ({@link heldImages}), live ones included. */
  heldImages(): number {
    return heldImages(this.base?.view ?? []);
  }

  /** The disk entries of the current base, or undefined when there is none. */
  diskEntries(): TranscriptEntry[] | undefined {
    return this.base?.disk;
  }

  /**
   * Starts the transcript from what is on disk (empty for a new conversation). Live ops index after it. `measured`:
   * `contextUsed` is the count the agent gave at the newest answer's end.
   */
  seed(
    entries: readonly TranscriptEntry[],
    turns: readonly TurnMetric[],
    transcriptError: string | null,
    contextUsed: number | null = null,
    measured = false,
  ): void {
    this.version += 1;
    const reducer = new TranscriptReducer(this.deps.shotBytes === undefined ? {} : { shotBytes: this.deps.shotBytes });
    reducer.seed(entries, turns, contextUsed);
    const needles = this.needles();
    this.open.clear();
    this.queue = [];
    this.clearTimer();
    this.typed = null;
    this.unsent = new Set();
    this.retryShown = null;
    this.base = {
      reducer,
      disk: entries.map((e) => ({ ...e })),
      view: entries.map((e) => redactEntry(e, needles)),
      turns: redactDeep(
        turns.map((t) => ({ ...t })),
        needles,
      ),
      transcriptError,
      contextUsed,
      measured: measured && contextUsed !== null,
    };
    this.refeedUi();
  }

  dropBase(): void {
    this.version += 1;
    this.base = null;
    this.open.clear();
    this.queue = [];
    this.clearTimer();
  }

  /**
   * Adds a page. It gets a complete `sync` first, carrying the current `seq`. `ui: 1`: the page draws the generated UI;
   * it gets the trees only while the conversation has a UI feed ({@link setUiFeed}).
   */
  attach(sink: ConversationSink, host: HostView, opts: { ui?: 1 } = {}): () => void {
    if (this.base !== null) {
      const fixes: TranscriptOp[] = [];
      this.rekeyOpen(this.needles(), fixes);
      this.commit(fixes);
    }
    this.flush();
    const state: SinkState = { seq: this.seq, ui: opts.ui === 1 && this.uiFeed !== null ? 1 : 0 };
    this.sinks.set(sink, state);
    this.safeSend(sink, this.syncEvents(host)(state.seq, state.ui === 1));
    return () => {
      this.sinks.delete(sink);
      if (this.sinks.size === 0) {
        if (this.uiFeed !== null && this.queue.length > 0) this.uiFeed.changes(mergeTextOps(this.queue), this.open);
        this.queue = [];
        this.clearTimer();
      }
      this.closeUiIfIdle();
    };
  }

  /** A fresh `sync` to every attached page, each with its own next `seq` (after a hot → cold switch re-read the disk). */
  resync(host: HostView): void {
    this.flush();
    if (this.base !== null) {
      const fixes: TranscriptOp[] = [];
      this.rekeyOpen(this.needles(), fixes);
      for (const op of fixes) applyOp(this.base.view, this.base.turns, op);
      if (fixes.length > 0) this.refeedUi();
    }
    if (this.sinks.size === 0) return;
    this.seq += 1;
    const sync = this.syncEvents(host);
    for (const [sink, state] of Array.from(this.sinks)) {
      state.seq += 1;
      this.safeSend(sink, sync(state.seq, state.ui === 1));
    }
  }

  /**
   * The UI feed, given before the first page that draws the UI attaches: it reads every answer that holds a fence.
   * False when the conversation has one (or is gone). The feed is closed and dropped once no such page is attached and
   * no hold ({@link holdUi}) is out.
   */
  setUiFeed(feed: UiFeed): boolean {
    if (this.uiFeed !== null || this.closed) return false;
    this.flush();
    this.uiFeed = feed;
    this.refeedUi();
    return true;
  }

  /** The conversation has a UI feed now. */
  get uiOn(): boolean {
    return this.uiFeed !== null;
  }

  /** Keeps the UI feed open while a pass or an input runs, until the returned release. */
  holdUi(): () => void {
    this.uiHolds += 1;
    let held = true;
    return () => {
      if (!held) return;
      held = false;
      this.uiHolds -= 1;
      this.closeUiIfIdle();
    };
  }

  /** The ops of an input or a pass: one ui-only event, after the queued text, to the pages that draw the UI. */
  uiOps(ui: readonly UiOp[]): void {
    if (this.closed || ui.length === 0) return;
    this.flush();
    this.broadcast({ type: 'ops', seq: 0, ops: [], ui: [...ui] }, true);
  }

  /**
   * A rewind removed the entries from `index` on: the transcript starts again from the ones before it, with the metrics
   * of the turns whose end is kept, and every page gets a fresh `sync`. The context is unknown until it is read again.
   * Returns the kept entries as the reducer holds them (not redacted); none with no base.
   */
  cut(index: number, host: HostView): TranscriptEntry[] {
    if (this.base === null) return [];
    this.flush();
    this.uiFeed?.cut(Math.max(0, index));
    const { entries, turns } = this.base.reducer.snapshot();
    const kept = entries.slice(0, Math.max(0, index)).map((e) => ({ ...e }));
    let ends = 0;
    for (const entry of kept) if (entry.kind === 'turn-end') ends += 1;
    this.lastEnd = null;
    const unsent = [...this.unsent].filter((at) => at < index);
    this.seed(kept, turns.slice(0, ends), this.base.transcriptError, null);
    this.unsent = new Set(unsent);
    this.resync(host);
    return kept;
  }

  /** The conversation's context in tokens, read with no line of the agent (after a rewind). */
  contextRead(used: number): void {
    if (this.base !== null) this.emitOps(this.base.reducer.setContext(used));
  }

  /** The entries as the page was sent them (redacted); none with no base. */
  shownEntries(): readonly TranscriptEntry[] {
    return this.base?.view ?? [];
  }

  /** A rewind of the conversation ended: numbered, and kept for the `sync` of a page that missed the event. */
  rewound(end: RewindEnd): void {
    this.lastRewind = { n: (this.lastRewind?.n ?? 0) + 1, end };
    this.event({ type: 'rewind', seq: 0, n: this.lastRewind.n, end });
  }

  /** A live update line from the agent. */
  applyLine(line: UpdateLine): void {
    if (this.base === null) return;
    this.emitOps(this.base.reducer.apply(line));
    this.retryChanged();
  }

  /** The user's prompt, pushed when it is accepted (the agent does not echo it); `picturesRef` reads its pictures. */
  userPrompt(text: string, attachments: UserAttachment[] = [], picturesRef?: string): void {
    this.lastEnd = null;
    if (this.base === null) return;
    this.version += 1;
    const ops = this.base.reducer.userPrompt(text, attachments, undefined, picturesRef);
    let index = this.base.view.length;
    let at: number | null = null;
    for (const op of ops) {
      if (op.op !== 'push') continue;
      if (op.entry.kind === 'user') {
        at = index;
        break;
      }
      index += 1;
    }
    this.emitOps(ops);
    this.retryChanged();
    const shown = at === null ? undefined : this.base.view[at];
    this.typed = shown?.kind === 'user' ? { index: at!, text: shown.text } : null;
  }

  /**
   * The prompt pushed last (typed, or the automatic `continue`), as the page was sent it, while it is still in the
   * view; null when this base holds none.
   */
  typedPrompt(): Extract<TranscriptEntry, { kind: 'user' }> | null {
    const typed = this.typed;
    if (this.base === null || typed === null) return null;
    const entry = this.base.view[typed.index];
    return entry?.kind === 'user' && entry.text === typed.text ? entry : null;
  }

  /**
   * A hook blocked the prompt pushed last: the agent stores no chunk of it, so it leaves the transcript (the rest stays
   * as it is) and every page gets a fresh `sync`.
   */
  dropTypedPrompt(host: HostView): void {
    if (this.base === null || this.typedPrompt() === null) return;
    const at = this.typed!.index;
    this.flush();
    const { entries, turns } = this.base.reducer.snapshot();
    const kept = entries.filter((_, i) => i !== at).map((e) => ({ ...e }));
    const unsent = [...this.unsent].filter((i) => i !== at).map((i) => (i > at ? i - 1 : i));
    const measured = this.base.measured;
    this.seed(kept, turns, this.base.transcriptError, this.base.contextUsed);
    this.base!.measured = measured;
    this.unsent = new Set(unsent);
    this.resync(host);
  }

  /** The turn of the prompt pushed last ended before the prompt went to the agent. */
  promptUnsent(): void {
    if (this.typedPrompt() !== null) this.unsent.add(this.typed!.index);
  }

  /** The view indices of prompts that never went to the agent, in this base. */
  unsentPrompts(): ReadonlySet<number> {
    return this.unsent;
  }

  /** The user's note on a call denied with one: the agent stores it but sends no live copy. Never starts a turn. */
  noteSent(text: string): void {
    if (this.base === null) return;
    this.version += 1;
    this.emitOps(this.base.reducer.note(text));
  }

  /** Work: a Send now the agent took: the agent stores it only once the model read it and sends no live copy. */
  steerSent(text: string): void {
    if (this.base === null) return;
    this.version += 1;
    this.emitOps(this.base.reducer.steer(text));
  }

  /** A model switch the user made between turns. */
  modelSwitch(modelId: string): void {
    if (this.base === null) return;
    this.version += 1;
    this.emitOps(this.base.reducer.modelSwitch(modelId));
  }

  setInfo(patch: Partial<ConversationInfo>): void {
    this.info = { ...this.info, ...patch };
    this.event({ type: 'conversation', seq: 0, conversation: this.publicInfo() });
  }

  turnChanged(turn: TurnState): void {
    this.event({ type: 'turn', seq: 0, turn });
  }

  compactionChanged(compaction: CompactionState | null, end?: CompactOutcome): void {
    // A compaction adds no entry and runs for minutes: the held-back tail of the open text must go out now.
    if (compaction !== null) this.closeOpenText();
    this.event({
      type: 'compaction',
      seq: 0,
      compaction: compaction === null ? null : { ...compaction },
      ...(end === undefined ? {} : { end }),
    });
  }

  hookRunChanged(hookRun: HookRunState | null): void {
    // A hook batch adds no entry and can hold the turn for minutes: the held-back tail of the open text must go out now.
    if (hookRun !== null) this.closeOpenText();
    this.event({
      type: 'hook-run',
      seq: 0,
      hookRun: hookRun === null ? null : redactDeep({ ...hookRun }, this.needles()),
    });
  }

  recapChanged(recap: RecapState | null, end?: RecapEnd): void {
    this.event({
      type: 'recap',
      seq: 0,
      recap: recap === null ? null : { ...recap },
      ...(end === undefined ? {} : { end }),
    });
  }

  /** The agent's session mode as its stored and live mode lines say; null with no base. */
  modeState(): { mode: 'plan' | 'default' | 'ask'; moves: number } | null {
    return this.base?.reducer.modeState() ?? null;
  }

  /** The conversation's context in tokens as the page was sent it; null while unknown or with no base. */
  contextUsed(): number | null {
    return this.base?.contextUsed ?? null;
  }

  /** `contextUsed` is the agent's count at an answer's end ({@link Base} `measured`); false with no base. */
  contextMeasured(): boolean {
    return this.base?.measured ?? false;
  }

  /** The agent no longer holds the conversation: its next load counts the items by its own estimate. */
  agentUnloaded(): void {
    if (this.base !== null) this.base.measured = false;
  }

  /** The agent's count at the end of the user's turn, checked against that answer's own model call. */
  answerCounted(used: number): void {
    if (this.base === null) return;
    this.emitOps(this.base.reducer.setContext(used));
    this.base.measured = true;
  }

  /** Why the stored transcript could not be read whole; null when it could, and with no base. */
  transcriptError(): string | null {
    return this.base?.transcriptError ?? null;
  }

  /** The turn metrics of the current base; none with no base. */
  turnMetrics(): readonly TurnMetric[] {
    return this.base?.turns ?? [];
  }

  /** Work: the host's workflow runs, the whole list, with the ops queued before it in the same event. */
  runsChanged(runs: readonly RunView[]): void {
    if (this.closed) return;
    this.clearTimer();
    const ops = this.queue.length === 0 ? null : mergeTextOps(this.queue);
    this.queue = [];
    const ui = ops === null ? undefined : this.uiFeed?.changes(ops, this.open);
    this.broadcast(
      {
        type: 'runs',
        seq: 0,
        runs: runs.map((r) => ({ ...r })),
        ...(ops === null ? {} : { ops }),
        ...(ui === undefined ? {} : { ui }),
      },
      true,
    );
  }

  /** Work: a run's `state.json`, read live: merged into its entry by the reader's rule, so the page gets its history. */
  runState(state: RunState, fileTs: number): void {
    if (this.base === null) return;
    this.emitOps(this.base.reducer.mergeRun(state.runId, (entry) => mergeRunState(entry, state, fileTs)));
  }

  /** Work: the live facts of the background work, the whole state; monitor output redacted. */
  activityChanged(live: LiveActivity): void {
    this.event({ type: 'activity', seq: 0, live: liveCopy(live, this.needles()) });
  }

  /** Work: an Agent view's ops, or the stored list at its agent's end; its watch redacted them. */
  agentEntries(event: Extract<ConversationEvent, { type: 'agent-entries' }>): void {
    this.event(event);
  }

  /**
   * The loaded session's command list changed (the whole list, as the page may draw it), or the agent exited (null).
   */
  commandsChanged(commands: readonly CommandView[] | null): void {
    this.event({
      type: 'commands',
      seq: 0,
      commands: commands === null ? null : shownCommands(commands, this.needles()),
    });
  }

  /** The queued messages changed: the whole state, redacted. */
  queueChanged(state: QueueState): void {
    this.queued = state;
    this.event({ type: 'queue', seq: 0, queue: redactDeep(state, this.needles()) });
  }

  turnEnded(end: TurnEnd): void {
    this.closeOpenText();
    const lastEnd: TurnEnd = { turnId: end.turnId };
    if (end.outcome !== undefined) lastEnd.outcome = end.outcome;
    if (end.failure !== undefined) lastEnd.failure = end.failure;
    if (end.unsent === true) lastEnd.unsent = true;
    if (end.blocked !== undefined) lastEnd.blocked = end.blocked;
    if (end.model !== undefined) {
      const needles = this.needles();
      const id = (value: string | null): string | null => (value === null ? null : redactText(value, needles));
      lastEnd.model = {
        previous: id(end.model.previous),
        next: id(end.model.next),
        reason: redactTitle(end.model.reason, needles),
      };
    }
    this.lastEnd = lastEnd;
    this.event({ type: 'turn', seq: 0, turn: null, ...lastEnd });
  }

  interaction(interaction: Interaction): void {
    this.event({ type: 'interaction', seq: 0, interaction: redactDeep(interaction, this.needles()) });
  }

  interactionClosed(id: string, reason: 'answered' | 'cancelled' | 'expired'): void {
    this.event({ type: 'interaction-closed', seq: 0, id, reason });
  }

  /** Every permission mark, oldest first. */
  permissionMarks(): readonly PermissionMark[] {
    return this.marks;
  }

  /** A permission mark: kept (card text for the newest {@link MARK_CARDS_KEPT}) and sent, redacted. */
  permissionMark(mark: PermissionMark): void {
    const kept = redactDeep(mark, this.needles());
    this.marks.push(kept);
    if ((kept.kind === 'allowed' || kept.kind === 'denied') && kept.card !== null) this.cards += 1;
    while (this.cards > MARK_CARDS_KEPT && this.cardFrom < this.marks.length) {
      const old = this.marks[this.cardFrom]!;
      if ((old.kind === 'allowed' || old.kind === 'denied') && old.card !== null) {
        this.marks[this.cardFrom] = { ...old, card: null };
        this.cards -= 1;
      }
      this.cardFrom += 1;
    }
    this.event({ type: 'permission-mark', seq: 0, mark: kept });
  }

  /** A never-allow rule was removed: the marks of its calls read "rule removed", on every page and in later syncs. */
  ruleGone(ruleId: string): void {
    let changed = false;
    for (let i = 0; i < this.marks.length; i++) {
      const mark = this.marks[i]!;
      if (mark.kind !== 'denied' || mark.ruleId !== ruleId || mark.words === null) continue;
      this.marks[i] = { ...mark, words: null };
      changed = true;
    }
    if (changed) this.event({ type: 'rule-gone', seq: 0, ruleId });
  }

  /** A sign-in fill 1Password refused with its SDK switch off: kept (the newest {@link LOGIN_ENDS_KEPT}) and sent. */
  loginEnd(end: LoginEnd): void {
    const kept: LoginEnd = { at: end.at, login: end.login, cause: end.cause };
    this.loginEnds.push(kept);
    if (this.loginEnds.length > LOGIN_ENDS_KEPT) this.loginEnds.splice(0, this.loginEnds.length - LOGIN_ENDS_KEPT);
    this.event({ type: 'login-end', seq: 0, end: { ...kept } });
  }

  /** Each notice once: the same code for the same provider is not repeated. */
  notice(notice: ConversationNotice): void {
    if (this.notices.some((n) => n.code === notice.code && n.provider === notice.provider)) return;
    this.notices.push(notice);
    this.event({ type: 'notice', seq: 0, notice });
  }

  /** Every notice with this code goes away, on every page. */
  clearNotice(code: ConversationNotice['code']): void {
    const kept = this.notices.filter((n) => n.code !== code);
    if (kept.length === this.notices.length) return;
    this.notices.splice(0, this.notices.length, ...kept);
    this.event({ type: 'notice-cleared', seq: 0, code });
  }

  /** The conversation is deleted (or never existed): every page is told, and the stream ends. */
  gone(reason: 'deleted' | 'unknown'): void {
    this.event({ type: 'gone', seq: 0, reason });
    this.closed = true;
    this.sinks.clear();
    this.clearTimer();
    this.dropUi();
  }

  /** The title as the list row shows it. */
  shownTitle(): string {
    return redactTitle(this.info.title, this.needles());
  }

  publicInfo(): ConversationInfo {
    const info: ConversationInfo = { ...this.info, perfMetrics: this.info.perfMetrics === true };
    const cwd = info.mode === 'work' ? info.cwd : null;
    if (cwd !== null && cwd !== '' && this.deps.noFolder?.(cwd) === true) info.noFolder = true;
    return redactDeep(info, this.needles());
  }

  /** Sends what is queued now. */
  flush(): void {
    this.clearTimer();
    if (this.queue.length === 0) {
      // An answer that ended with no last text: its fences still settle.
      const ui = this.uiFeed?.changes([], this.open);
      if (ui !== undefined) this.broadcast({ type: 'ops', seq: 0, ops: [], ui }, true);
      return;
    }
    const ops = mergeTextOps(this.queue);
    this.queue = [];
    const ui = this.uiFeed?.changes(ops, this.open);
    this.broadcast({ type: 'ops', seq: 0, ops, ...(ui === undefined ? {} : { ui }) }, true);
  }

  // ── internals ───────────────────────────────────────────────────────────────────────────────────────────────────

  private needles(): string[] {
    return needleList(this.deps.needles());
  }

  /** The `sync` of each page: one body, its own `seq`, and the trees for a page that draws the UI. */
  private syncEvents(host: HostView): (seq: number, ui: boolean) => ConversationEvent {
    const body = this.syncEvent(host, 0);
    let trees: UiEntry[] | null = null;
    return (seq, ui) => {
      if (!ui || this.uiFeed === null) return { ...body, seq };
      trees ??= this.uiFeed.snapshot();
      return { ...body, seq, ui: trees };
    };
  }

  /** The feed reads the whole view again: after a reseed, or fixes applied straight to the view. */
  private refeedUi(): void {
    if (this.uiFeed === null || this.base === null) return;
    const ops: TranscriptOp[] = this.base.view.map((entry, index) => ({ op: 'set', index, entry }));
    this.uiFeed.changes(ops, this.open);
  }

  private closeUiIfIdle(): void {
    if (this.uiFeed === null || this.uiHolds > 0) return;
    for (const state of this.sinks.values()) if (state.ui === 1) return;
    this.dropUi();
  }

  private dropUi(): void {
    const feed = this.uiFeed;
    if (feed === null) return;
    this.uiFeed = null;
    void feed.close().catch(() => {});
  }

  private syncEvent(host: HostView, seq: number): Extract<ConversationEvent, { type: 'sync' }> {
    const needles = this.needles();
    return {
      type: 'sync',
      seq,
      conversation: this.publicInfo(),
      entries: this.base === null ? [] : this.base.view.map((e) => redactEntry(e, needles)),
      turns:
        this.base === null
          ? []
          : redactDeep(
              this.base.turns.map((t) => ({ ...t })),
              needles,
            ),
      turn: host.turn,
      interactions: redactDeep(host.interactions, needles),
      notices: [...this.notices],
      transcriptError: this.base?.transcriptError ?? null,
      permissionMarks: redactDeep(
        this.marks.map((m) => ({ ...m })),
        needles,
      ),
      ...(this.loginEnds.length === 0 ? {} : { loginEnds: this.loginEnds.map((end) => ({ ...end })) }),
      ...(this.lastEnd === null ? {} : { lastEnd: { ...this.lastEnd } }),
      ...(this.base === null || this.base.contextUsed === null ? {} : { contextUsed: this.base.contextUsed }),
      ...(host.compaction === null ? {} : { compaction: { ...host.compaction } }),
      ...(host.hookRun === null ? {} : { hookRun: redactDeep({ ...host.hookRun }, needles) }),
      ...(host.recap === null ? {} : { recap: { ...host.recap } }),
      ...(this.lastRewind === null ? {} : { rewindEnd: { n: this.lastRewind.n, end: { ...this.lastRewind.end } } }),
      ...(this.retryShown === null ? {} : { retry: { ...this.retryShown } }),
      runs: host.runs.map((r) => ({ ...r })),
      live: liveCopy(host.live, needles),
      ...(this.queued.count === 0 && this.queued.held === null ? {} : { queue: redactDeep(this.queued, needles) }),
      ...(host.commands === null ? {} : { commands: shownCommands(host.commands, needles) }),
    };
  }

  /** Redacts and holds back text, applies the result to the view, and queues it for the next flush. */
  private emitOps(ops: TranscriptOp[]): void {
    if (this.base === null || ops.length === 0) return;
    const needles = this.needles();
    const out: TranscriptOp[] = [];
    this.rekeyOpen(needles, out);
    for (const op of ops) {
      if (op.op === 'push') {
        this.closeOpenTextInto(out);
        const entry = redactEntry(op.entry, needles);
        const index = this.base.view.length + countPushes(out);
        if (isText(entry)) {
          const redactor = new StreamRedactor(needles);
          entry.text = redactor.push((op.entry as typeof entry).text);
          this.open.set(index, redactor);
        }
        out.push({ op: 'push', entry });
      } else if (op.op === 'text') {
        let redactor = this.open.get(op.index);
        if (redactor === undefined) {
          const shown = this.base.view[op.index];
          redactor = new StreamRedactor(needles, shown !== undefined && isText(shown) ? shown.text : '');
          this.open.set(op.index, redactor);
        }
        const safe = redactor.push(op.append);
        if (safe !== '' || op.endTs !== undefined) {
          out.push({
            op: 'text',
            index: op.index,
            append: safe,
            ...(op.endTs === undefined ? {} : { endTs: op.endTs }),
          });
        }
      } else if (op.op === 'set') {
        this.open.delete(op.index);
        out.push({ op: 'set', index: op.index, entry: redactEntry(op.entry, needles) });
      } else if (op.op === 'context') {
        out.push(op);
      } else {
        this.closeOpenTextInto(out);
        out.push({ op: 'metric', metric: redactDeep({ ...op.metric }, needles) });
      }
    }
    this.commit(out);
  }

  /** The running answer's last retry episode changed: every page gets it (redacted), or null once the answer ended. */
  private retryChanged(): void {
    if (this.base === null) return;
    const open = this.base.reducer.retryLive();
    const shown = open === null ? null : redactEntry(open, this.needles());
    if (JSON.stringify(shown) === JSON.stringify(this.retryShown)) return;
    this.retryShown = shown?.kind === 'notice' && shown.code === 'retry' ? shown : null;
    this.event({ type: 'retry', seq: 0, retry: this.retryShown === null ? null : { ...this.retryShown } });
  }

  private closeOpenText(): void {
    const out: TranscriptOp[] = [];
    this.rekeyOpen(this.needles(), out);
    this.closeOpenTextInto(out);
    this.commit(out);
  }

  /**
   * A key that became known while a text entry streams: the whole entry is rescanned, and a `set` op replaces the
   * text the page already has (part of the key may have been sent before it was a needle). An answer that ended
   * before the key was known gets a `set` op too: the UI feed draws its views from the view's text, and its stored
   * pass results are drawn again from their redacted text.
   */
  private rekeyOpen(needles: readonly string[], out: TranscriptOp[]): void {
    if (needles.length === this.openNeedles.length && needles.every((n, i) => n === this.openNeedles[i])) return;
    this.openNeedles = needles;
    if (this.base === null) return;
    for (const [index, redactor] of this.open) {
      const next = redactor.rekey(needles);
      this.open.set(index, next.redactor);
      const entry = this.base.view[index];
      if (entry !== undefined && isText(entry) && entry.text !== next.text) {
        out.push({ op: 'set', index, entry: { ...entry, text: next.text } });
      }
    }
    for (const [index, entry] of this.base.view.entries()) {
      if (entry.kind !== 'assistant' || this.open.has(index)) continue;
      const text = redactText(entry.text, needles);
      if (text !== entry.text) out.push({ op: 'set', index, entry: { ...entry, text } });
    }
    const ui = this.uiFeed?.rekey((text) => redactText(text, needles)) ?? [];
    if (ui.length > 0) this.broadcast({ type: 'ops', seq: 0, ops: [], ui }, true);
  }

  private closeOpenTextInto(out: TranscriptOp[]): void {
    for (const [index, redactor] of this.open) {
      const rest = redactor.flush();
      if (rest !== '') out.push({ op: 'text', index, append: rest });
    }
    this.open.clear();
  }

  private commit(ops: TranscriptOp[]): void {
    if (this.base === null || ops.length === 0) return;
    // One `turn_completed` gives its turn-end entry, then its metric: measured only for an `end_turn` with model calls
    // that the agent did not stop itself.
    // A new count, a model change or a finished compaction leaves the agent's estimate until the next answer ends.
    let answered = false;
    for (const op of ops) {
      if (op.op === 'context') {
        this.base.contextUsed = op.used;
        this.base.measured = false;
        continue;
      }
      applyOp(this.base.view, this.base.turns, op);
      if (op.op === 'metric') {
        this.base.measured = answered && op.metric.copied !== true && (op.metric.modelCalls ?? 0) > 0;
        answered = false;
      } else if (op.op === 'push') {
        const entry = op.entry;
        const done = entry.kind === 'compaction' && entry.outcome === 'done';
        if (entry.kind === 'turn-end' || entry.kind === 'model' || done) {
          answered = entry.kind === 'turn-end' && entry.stopReason === 'end_turn' && entry.agentStopped !== true;
          this.base.measured = false;
        }
      }
    }
    if (this.closed) return;
    if (this.sinks.size === 0) {
      this.uiFeed?.changes(ops, this.open);
      return;
    }
    this.queue.push(...ops);
    if (this.timer === null) {
      this.timer = setTimeout(() => {
        this.timer = null;
        this.flush();
      }, this.flushMs);
    }
  }

  /** Every non-op event: the queue goes first, then the event at once. */
  private event(event: ConversationEvent): void {
    if (this.closed) return;
    this.flush();
    this.broadcast(event, true);
  }

  /**
   * Per page: one that draws the UI gets the event as it is; another gets it without `ui`, and never a ui-only event.
   * Each page's `seq` moves only with a numbered event it gets.
   */
  private broadcast(event: ConversationEvent, numbered: boolean): void {
    if (this.sinks.size === 0) return;
    const uiOnly = event.type === 'ops' && event.ops.length === 0 && event.ui !== undefined;
    if (numbered && !uiOnly) this.seq += 1;
    const plain = withoutUi(event);
    for (const [sink, state] of Array.from(this.sinks)) {
      if (uiOnly && state.ui !== 1) continue;
      if (numbered) state.seq += 1;
      this.safeSend(sink, { ...(state.ui === 1 ? event : plain), seq: state.seq });
    }
  }

  private safeSend(sink: ConversationSink, event: ConversationEvent): void {
    try {
      sink(event);
    } catch {
      this.sinks.delete(sink);
      this.closeUiIfIdle();
    }
  }

  private clearTimer(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
  }
}

/** The event as a page that draws no UI gets it. */
function withoutUi(event: ConversationEvent): ConversationEvent {
  if (!('ui' in event)) return event;
  const { ui: _ui, ...rest } = event;
  return rest as ConversationEvent;
}

function countPushes(ops: readonly TranscriptOp[]): number {
  let n = 0;
  for (const op of ops) if (op.op === 'push') n++;
  return n;
}

/** Applies one op to an entry list, as the page does. A `context` op changes no entry. */
export function applyOp(entries: TranscriptEntry[], turns: TurnMetric[], op: TranscriptOp): void {
  switch (op.op) {
    case 'push':
      entries.push({ ...op.entry });
      return;
    case 'text': {
      const entry = entries[op.index];
      if (entry !== undefined && isText(entry)) {
        entries[op.index] = {
          ...entry,
          text: entry.text + op.append,
          ...(op.endTs === undefined ? {} : { endTs: op.endTs }),
        };
      }
      return;
    }
    case 'set':
      if (op.index >= 0 && op.index < entries.length) entries[op.index] = { ...op.entry };
      return;
    case 'metric':
      turns.push({ ...op.metric });
      return;
    case 'context':
      return;
  }
}

/** Consecutive `text` ops on one index become one; of the `context` ops only the last is kept, at the end. */
export function mergeTextOps(ops: readonly TranscriptOp[]): TranscriptOp[] {
  const out: TranscriptOp[] = [];
  let context: TranscriptOp | null = null;
  for (const op of ops) {
    if (op.op === 'context') {
      context = op;
      continue;
    }
    const last = out[out.length - 1];
    if (op.op === 'text' && last !== undefined && last.op === 'text' && last.index === op.index) {
      const endTs = op.endTs ?? last.endTs;
      out[out.length - 1] = {
        op: 'text',
        index: op.index,
        append: last.append + op.append,
        ...(endTs === undefined ? {} : { endTs }),
      };
    } else {
      out.push(op);
    }
  }
  if (context !== null) out.push(context);
  return out;
}
