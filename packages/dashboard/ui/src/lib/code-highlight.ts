/**
 * Syntax colors for code blocks. The tokenizer (Shiki's TextMate grammars) runs in one module worker,
 * `code-highlight.worker.ts`, started with the first colored block; this side only draws its tokens. One regex search
 * cannot be stopped, so a worker that stays silent while it has work is ended: the block it was on stays plain from
 * that line, and a new worker takes the other blocks. Without a worker every block is plain text.
 *
 * The text may be model output: the result is roles and text, never markup.
 */

import type { CodeGrammar } from './code-lang';
import { CODE_ROLES, type CodeRole } from './code-theme';

/** A run of one role. */
export interface CodeToken {
  role: CodeRole;
  text: string;
}

/** One source line, without its line feed. */
export type CodeLine = readonly CodeToken[];

/** What to draw: `chunks` are finished lines, each followed by a line feed; then `tail`; then `rest` as plain text. */
export interface CodeView {
  chunks: readonly (readonly CodeLine[])[];
  /** The last line while it has no line feed yet. */
  tail: CodeLine | null;
  /** Text drawn plain: past a cap, or not tokenized yet. */
  rest: string;
}

/**
 * To the worker. `update` hands a session the text from `from` on, where its state stands (`reset`: from the start,
 * on a new state). Lines over `lineChars` or of `slowChars` or more stop the session.
 */
export type ToWorker =
  | {
      kind: 'update';
      session: number;
      epoch: number;
      grammar: CodeGrammar;
      reset: boolean;
      from: number;
      text: string;
      lineChars: number;
      slowChars: number;
    }
  | { kind: 'close'; session: number };

/**
 * From the worker. A `step` comes before each line it tokenizes, with the lines finished since the last message; the
 * line it starts begins at `done`. `end` closes a job: `tail` is the open last line, `stop` says the line at `done`
 * ('line') or everything from there ('block') is not read, `lost` that the worker has no state for the session.
 */
export type FromWorker =
  | { kind: 'ready' }
  | { kind: 'step'; session: number; epoch: number; lines: CodeLine[]; done: number; cold: boolean }
  | {
      kind: 'end';
      session: number;
      epoch: number;
      lines: CodeLine[];
      done: number;
      tail: CodeLine | null;
      stop: 'line' | 'block' | null;
      lost?: true;
      failed?: true;
    };

/** Lines of one memoized chunk: a growing block redraws at most this many lines. */
export const CODE_CHUNK_LINES = 64;
/** The longest line colored. The watchdog bounds the time of any line; these bound memory and the wait. */
const MODEL_LINE_CHARS = 5000;
const OWN_LINE_CHARS = 20_000;
/**
 * A busy worker silent this long is stuck in one regex search. A grammar's first line also compiles its patterns
 * (worst 45.7 ms of 29 grammars in Electron on an M5 Max), so a cold one gets longer.
 */
const QUIET_MS = 250;
const COLD_QUIET_MS = 1000;
const TICK_MS = 50;
/** Workers ended per window; then every block is plain. */
const KILLS_MAX = 8;
/** An ended worker's thread runs on for about 2 s (Chromium stops it then, even inside a regex search). */
const DYING_MS = 2100;
const DYING_MAX = 2;
/** Workers that fail after they started, one after the other, before every block is plain. */
const CRASHES_MAX = 2;
/**
 * The nodes all blocks together may add in one frame, each to make and lay out: a token, or a line's own block. A long
 * or dense block, or many blocks at once (a remount from the settled cache), show over several frames, not in one
 * task. A line is drawn whole, so one with more tokens is drawn plain.
 */
const FRAME_TOKENS = 5000;
/** The open last line is drawn again on each update of its block, so one with more tokens is drawn plain. */
const TAIL_TOKENS = 1000;
/** The pace of the frames where there are no animation frames. */
const FRAME_MS = 16;
/**
 * Lines of one long job that arrive within this time are drawn together: each redraw shapes the block's plain rest
 * again (a 1,430-line CJK block redrawn every 16 ms spent 514 ms shaping text, every 100 ms 136 ms).
 */
const STEP_MS = 100;
/**
 * Settled passes kept so a block that mounts again (the cited answer, a reopened conversation) is drawn in color at
 * once. Tokens are what cost memory (60 to 80 B each), so both are capped; a block over either `RECENT_BLOCK_` cap is
 * never kept.
 */
const RECENT_MAX = 32;
const RECENT_CHARS = 1_000_000;
const RECENT_TOKENS = 200_000;
const RECENT_BLOCK_CHARS = 200_000;
const RECENT_BLOCK_TOKENS = 100_000;

/** The tokens of the open last line, for the text they were read from. */
interface OpenLine {
  readonly text: string;
  readonly tokens: CodeLine;
}

/** The line at `done` that is not read; `text` null: no line after `done` is read until the text is replaced. */
interface Stop {
  readonly text: string | null;
}

/** What a view drew, line by line: shown again, reshaped to the new text, until the worker catches up. */
interface Drawn {
  readonly lines: readonly CodeLine[];
  readonly texts: readonly string[];
  readonly tail: OpenLine | null;
}

/** A settled pass over one text: what a later session of the same text takes over. Never changed once made. */
interface Settled {
  readonly grammar: CodeGrammar;
  readonly ownText: boolean;
  readonly code: string;
  readonly chunks: readonly (readonly CodeLine[])[];
  readonly lines: number;
  readonly tokens: number;
  readonly done: number;
  readonly tail: OpenLine | null;
  readonly stop: Stop | null;
}

interface Job {
  readonly session: CodeSession;
  readonly epoch: number;
  /** The whole text the job is part of. */
  readonly code: string;
}

/**
 * Per grammar, the shortest line a worker was ended on and how often: in this window no line that long is read, after
 * a second end none half as long, after a third none at all.
 */
interface SlowLines {
  chars: number;
  kills: number;
}
const modelSlowLines = new Map<CodeGrammar, SlowLines>();
const ownSlowLines = new Map<CodeGrammar, SlowLines>();

function slowCharsOf(grammar: CodeGrammar, ownText: boolean): number {
  const slow = (ownText ? ownSlowLines : modelSlowLines).get(grammar);
  if (slow === undefined) return Number.POSITIVE_INFINITY;
  if (slow.kills === 1) return slow.chars;
  return slow.kills === 2 ? Math.ceil(slow.chars / 2) : 1;
}

let worker: Worker | null = null;
let phase: 'none' | 'starting' | 'ready' | 'off' = 'none';
let crashes = 0;
let kills = 0;
/** When each ended worker was ended, oldest first. */
const dying: number[] = [];
let restart: ReturnType<typeof setTimeout> | undefined;
/** Mounted sessions. */
const open = new Set<CodeSession>();
/** Jobs the worker has not ended, by session id. */
const jobs = new Map<number, Job>();
let lastStep: { session: number; epoch: number; done: number; cold: boolean } | null = null;
let quiet = 0;
let tickAt = 0;
let ticker: ReturnType<typeof setTimeout> | undefined;

function stopTicker(): void {
  if (ticker !== undefined) clearTimeout(ticker);
  ticker = undefined;
}

/** Silence counts only on ticks that ran on time: a busy page may hold the worker's messages back. */
function tick(): void {
  ticker = undefined;
  if (phase !== 'ready' || jobs.size === 0) return;
  const now = performance.now();
  quiet += Math.min(now - tickAt, TICK_MS);
  tickAt = now;
  if (quiet >= (lastStep?.cold === true ? COLD_QUIET_MS : QUIET_MS)) kill();
  else ticker = setTimeout(tick, TICK_MS);
}

function pumpAll(): void {
  for (const session of open) session.pump();
}

/** Every session loses its state in the worker; the ones with work send it again. */
function drop(): void {
  if (worker !== null) worker.terminate();
  worker = null;
  jobs.clear();
  lastStep = null;
  stopTicker();
  for (const session of open) session.detach();
}

function turnOff(): void {
  drop();
  phase = 'off';
  for (const session of open) session.off();
}

function kill(): void {
  const step = lastStep;
  const stuck = step === null ? undefined : jobs.get(step.session);
  dying.push(performance.now());
  kills += 1;
  drop();
  if (step !== null && stuck !== undefined) stuck.session.killed(stuck, step.epoch, step.done);
  if (kills >= KILLS_MAX) {
    turnOff();
    return;
  }
  phase = 'none';
  pumpAll();
}

function crash(): void {
  const started = phase === 'ready';
  drop();
  crashes += 1;
  if (!started || crashes >= CRASHES_MAX) {
    turnOff();
    return;
  }
  phase = 'none';
  pumpAll();
}

function receive(message: FromWorker): void {
  quiet = 0;
  if (message.kind === 'ready') {
    phase = 'ready';
    pumpAll();
    return;
  }
  const job = jobs.get(message.session);
  if (message.kind === 'step') {
    lastStep = { session: message.session, epoch: message.epoch, done: message.done, cold: message.cold };
    if (job !== undefined) job.session.stepped(job, message.epoch, message.lines, message.done);
    return;
  }
  lastStep = null;
  if (job === undefined || job.epoch !== message.epoch) return;
  jobs.delete(message.session);
  if (jobs.size === 0) stopTicker();
  if (message.failed !== true) crashes = 0;
  job.session.ended(job, message);
}

function startWorker(): void {
  const now = performance.now();
  while (dying.length > 0 && now - (dying[0] ?? now) >= DYING_MS) dying.shift();
  if (dying.length >= DYING_MAX) {
    restart ??= setTimeout(
      () => {
        restart = undefined;
        pumpAll();
      },
      (dying[0] ?? now) + DYING_MS - now,
    );
    return;
  }
  if (!('Worker' in globalThis)) {
    turnOff();
    return;
  }
  let started: Worker;
  try {
    started = new Worker(new URL('./code-highlight.worker.ts', import.meta.url), { type: 'module' });
  } catch {
    turnOff();
    return;
  }
  worker = started;
  phase = 'starting';
  started.addEventListener('message', (event: MessageEvent<FromWorker>) => {
    if (worker === started) receive(event.data);
  });
  const failed = (): void => {
    if (worker === started) crash();
  };
  started.addEventListener('error', failed);
  started.addEventListener('messageerror', failed);
}

/** Whether the worker takes jobs now; starts it when there is none. */
function ready(): boolean {
  if (phase === 'none' && restart === undefined) startWorker();
  return phase === 'ready' && worker !== null;
}

function send(job: Job, message: ToWorker & { kind: 'update' }): void {
  if (worker === null) return;
  worker.postMessage(message);
  jobs.set(message.session, job);
  if (ticker === undefined) {
    quiet = 0;
    tickAt = performance.now();
    ticker = setTimeout(tick, TICK_MS);
  }
}

/** Sessions with more to draw, in turn: one that drew in a frame goes behind the others. */
const waiting = new Set<CodeSession>();
/** The room left for what the next frame lays out: all that is drawn after one frame, before the next. */
let frameRoom = FRAME_TOKENS;
let frameAsked = false;

function askFrame(): void {
  if (frameAsked) return;
  frameAsked = true;
  if (typeof requestAnimationFrame === 'function') requestAnimationFrame(frame);
  else setTimeout(frame, FRAME_MS);
}

/** A frame lays out what was drawn since the last one: the room fills again, and the waiting sessions draw after it. */
function frame(): void {
  frameAsked = false;
  frameRoom = FRAME_TOKENS;
  if (waiting.size > 0) setTimeout(turns, 0);
}

/** Takes room for one line of `tokens`; false when it does not fit before the next frame. */
function spend(tokens: number): boolean {
  askFrame();
  const cost = tokens + 1;
  // The first line after a frame always fits: no line has more than `FRAME_TOKENS` tokens.
  if (cost > frameRoom && frameRoom < FRAME_TOKENS) return false;
  frameRoom = Math.max(0, frameRoom - cost);
  return true;
}

function later(session: CodeSession): void {
  waiting.add(session);
  askFrame();
}

/** The waiting sessions draw in turn while there is room. */
function turns(): void {
  const queue = [...waiting];
  waiting.clear();
  const drew: CodeSession[] = [];
  for (const session of queue) {
    if (frameRoom === 0) waiting.add(session);
    else if (session.turn() && waiting.delete(session)) drew.push(session);
  }
  for (const session of drew) waiting.add(session);
  if (waiting.size > 0) askFrame();
}

/** Most recently used first. */
const recent: Settled[] = [];
let recentChars = 0;
let recentTokens = 0;

function tokensOf(entry: Settled): number {
  return entry.tokens + (entry.tail?.tokens.length ?? 0);
}

function forget(entry: Settled | null): void {
  if (entry === null) return;
  const at = recent.indexOf(entry);
  if (at === -1) return;
  recent.splice(at, 1);
  recentChars -= entry.code.length;
  recentTokens -= tokensOf(entry);
}

function keep(entry: Settled): void {
  recent.unshift(entry);
  recentChars += entry.code.length;
  recentTokens += tokensOf(entry);
  while (recent.length > RECENT_MAX || recentChars > RECENT_CHARS || recentTokens > RECENT_TOKENS) {
    const last = recent[recent.length - 1];
    if (last === undefined) break;
    forget(last);
  }
}

const ROLES: ReadonlyMap<string, CodeRole> = new Map(CODE_ROLES.map((role) => [role, role]));

/** A line from the worker, made again here: each cloned token holds its own copy of its role's name. */
function ownLine(line: CodeLine): CodeLine {
  if (line.length > FRAME_TOKENS) return [{ role: 'variable', text: line.map((token) => token.text).join('') }];
  return line.map((token) => ({ role: ROLES.get(token.role) ?? 'variable', text: token.text }));
}

function textLength(line: CodeLine): number {
  let length = 0;
  for (const token of line) length += token.text.length;
  return length;
}

function sameLine(a: CodeLine, b: CodeLine): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i];
    const y = b[i];
    if (x === undefined || y === undefined || x.role !== y.role || x.text !== y.text) return false;
  }
  return true;
}

/** The line that starts at `at`, without its line feed. */
function lineAt(code: string, at: number): string {
  const feed = code.indexOf('\n', at);
  return feed === -1 ? code.slice(at) : code.slice(at, feed);
}

function isHigh(code: number): boolean {
  return code >= 0xd800 && code <= 0xdbff;
}

/** The tokens of `line` between two offsets of its text. */
function cut(line: CodeLine, from: number, to: number): CodeToken[] {
  const out: CodeToken[] = [];
  let at = 0;
  for (const token of line) {
    const end = at + token.text.length;
    const start = Math.max(at, from);
    const stop = Math.min(end, to);
    if (start < stop) {
      out.push(
        start === at && stop === end ? token : { role: token.role, text: token.text.slice(start - at, stop - at) },
      );
    }
    at = end;
  }
  return out;
}

/**
 * Tokens for `text` from the tokens of `before`, a line it was edited from: the unchanged start and end keep their
 * tokens, and the new middle takes the role around it (or none). Drawn only until the worker answers.
 */
function reshape(tokens: CodeLine, before: string, text: string): CodeLine {
  if (before === text) return tokens;
  const max = Math.min(before.length, text.length);
  let head = 0;
  while (head < max && before.charCodeAt(head) === text.charCodeAt(head)) head += 1;
  if (head > 0 && isHigh(text.charCodeAt(head - 1))) head -= 1;
  let tail = 0;
  while (tail < max - head && before.charCodeAt(before.length - 1 - tail) === text.charCodeAt(text.length - 1 - tail)) {
    tail += 1;
  }
  if (tail > 0 && isHigh(text.charCodeAt(text.length - tail - 1))) tail -= 1;
  const start = cut(tokens, 0, head);
  const end = cut(tokens, before.length - tail, before.length);
  const middle = text.slice(head, text.length - tail);
  if (middle === '') return [...start, ...end];
  const left = start[start.length - 1]?.role;
  const role = left !== undefined && left === end[0]?.role ? left : 'variable';
  return [...start, { role, text: middle }, ...end];
}

/** `chunks` with `lines` after them, the last chunk filled up first. */
function appendLines(
  chunks: readonly (readonly CodeLine[])[],
  lines: readonly CodeLine[],
): readonly (readonly CodeLine[])[] {
  const out = chunks.slice();
  const open = out[out.length - 1];
  let last: CodeLine[] = [];
  if (open !== undefined && open.length < CODE_CHUNK_LINES) {
    out.pop();
    last = [...open];
  }
  for (const line of lines) {
    if (last.length >= CODE_CHUNK_LINES) {
      out.push(last);
      last = [];
    }
    last.push(line);
  }
  if (last.length > 0) out.push(last);
  return out;
}

let nextSession = 1;

/** The tokens of one code block as its text changes. Call `view` while drawing and `want` after each commit. */
export class CodeSession {
  readonly grammar: CodeGrammar;
  /** Our own code wrote the text: longer lines are read, and its slow lines are kept apart from model text. */
  readonly ownText: boolean;
  private readonly id = nextSession++;
  private readonly listeners = new Set<() => void>();
  private revision = 0;
  /** The text to color: the latest given to `want`. */
  private wanted: string | null = null;
  /** Bumped when the pass starts over, so answers for the old pass are dropped. */
  private epoch = 0;
  /** The worker holds this session's state at `done`. */
  private attached = false;
  /** The text of the last job the worker ended. */
  private sent: string | null = null;
  private chunks: (readonly CodeLine[])[] = [];
  private lines = 0;
  private tokens = 0;
  /** The finished lines end at `done`: their text is `doneText`. */
  private done = 0;
  private doneText = '';
  private tail: OpenLine | null = null;
  private stop: Stop | null = null;
  /** How many finished lines a view draws, and where they end; whether it draws the open last line. */
  private shown = 0;
  private shownAt = 0;
  private tailShown = false;
  /** What was drawn before the pass started over. */
  private previous: Drawn | null = null;
  private last: { code: string; revision: number; view: CodeView | null; drawn: CodeView } | null = null;
  private closed = true;
  private timer: ReturnType<typeof setTimeout> | undefined;
  /** This session's entry in `recent`. */
  private settled: Settled | null = null;

  constructor(grammar: CodeGrammar, ownText: boolean) {
    this.grammar = grammar;
    this.ownText = ownText;
  }

  /** For `useSyncExternalStore`. */
  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  /** For `useSyncExternalStore`: changes when there is more to draw. */
  readonly getRevision = (): number => this.revision;

  /** What to draw for `code`, or null for plain text. */
  view(code: string): CodeView | null {
    const last = this.last;
    if (last !== null && last.code === code && last.revision === this.revision) return last.view;
    if (this.epoch === 0 && this.lines === 0 && this.tail === null && this.stop === null) this.adopt(code);
    const drawn = this.build(code);
    const view = drawn.chunks.length === 0 && drawn.tail === null ? null : drawn;
    this.last = { code, revision: this.revision, view, drawn };
    return view;
  }

  /** Colors `code`: sends what the worker has not seen. Call after each commit. */
  want(code: string): void {
    if (this.closed) {
      this.closed = false;
      open.add(this);
    }
    this.wanted = code;
    this.pump();
    if (this.pending()) later(this);
  }

  /** Releases the worker's state for this block. */
  close(): void {
    if (this.closed) return;
    this.closed = true;
    open.delete(this);
    waiting.delete(this);
    if (this.attached && worker !== null && phase === 'ready') worker.postMessage({ kind: 'close', session: this.id });
    this.attached = false;
    if (this.timer !== undefined) clearTimeout(this.timer);
    this.timer = undefined;
  }

  /** Sends the wanted text when no job of this session is out. */
  pump(): void {
    const code = this.wanted;
    if (code === null || this.closed || phase === 'off' || jobs.has(this.id) || code === this.sent) return;
    const extend = code.startsWith(this.doneText);
    if (extend && this.stop !== null) {
      if (this.stop.text === null || code.startsWith(this.stop.text, this.done)) return;
      this.stop = null;
    }
    if (!ready()) return;
    const reset = !extend || !this.attached;
    if (reset) this.restart();
    const message: ToWorker & { kind: 'update' } = {
      kind: 'update',
      session: this.id,
      epoch: this.epoch,
      grammar: this.grammar,
      reset,
      from: this.done,
      text: code.slice(this.done),
      lineChars: this.ownText ? OWN_LINE_CHARS : MODEL_LINE_CHARS,
      slowChars: slowCharsOf(this.grammar, this.ownText),
    };
    send({ session: this, epoch: this.epoch, code }, message);
    this.attached = true;
  }

  /** The worker is gone: its state for this session too. */
  detach(): void {
    this.attached = false;
  }

  /** No worker any more: what is drawn stays, nothing more comes. */
  off(): void {
    this.previous = null;
    this.flush();
  }

  /** The worker was ended on the line at `at` of this job: that line and the rest stay plain. */
  killed(job: Job, epoch: number, at: number): void {
    const line = lineAt(job.code, at);
    // An end during a grammar's load blames the line at `done`, which may be empty.
    const chars = Math.max(1, line.length);
    const memory = this.ownText ? ownSlowLines : modelSlowLines;
    const slow = memory.get(this.grammar);
    if (slow === undefined) memory.set(this.grammar, { chars, kills: 1 });
    else {
      slow.chars = Math.min(slow.chars, chars);
      slow.kills += 1;
    }
    if (epoch !== this.epoch || job.epoch !== this.epoch || at !== this.done) return;
    this.stop = { text: line };
    this.tail = null;
    this.sent = job.code;
    this.previous = null;
    this.flush();
  }

  /** Lines the worker finished. */
  stepped(job: Job, epoch: number, lines: readonly CodeLine[], done: number): void {
    if (epoch !== this.epoch || job.epoch !== this.epoch) return;
    if (!this.accept(job, lines, done)) this.lose();
    else if (this.shown === 0) later(this);
    else this.soon(STEP_MS);
  }

  /** This session's turn in a new frame: true when it showed more. */
  turn(): boolean {
    if (this.closed) return false;
    if (!this.reveal()) {
      if (this.pending()) waiting.add(this);
      return false;
    }
    this.redraw();
    return true;
  }

  /** The worker ended a job. */
  ended(job: Job, message: Extract<FromWorker, { kind: 'end' }>): void {
    if (message.epoch === this.epoch && job.epoch === this.epoch) {
      if (message.lost === true || !this.accept(job, message.lines, message.done)) this.lose();
      else {
        this.sent = job.code;
        if (message.failed === true || message.stop === 'block') this.stop = { text: null };
        else if (message.stop === 'line') this.stop = { text: lineAt(job.code, this.done) };
        else this.stop = null;
        this.tail = message.tail === null ? null : { text: job.code.slice(this.done), tokens: ownLine(message.tail) };
      }
    }
    this.pump();
    if (!jobs.has(this.id) && this.sent !== null && this.sent === this.wanted) this.remember(this.sent);
    this.flush();
  }

  /** The worker's answers do not fit this pass: the rest of the job is dropped and the pass starts over. */
  private lose(): void {
    this.attached = false;
    this.sent = null;
    this.epoch += 1;
  }

  /** Takes finished lines; false when they do not fit the text. */
  private accept(job: Job, lines: readonly CodeLine[], done: number): boolean {
    let at = this.done;
    for (const incoming of lines) {
      const before = this.previous?.lines[this.lines];
      const line = before !== undefined && sameLine(before, incoming) ? before : ownLine(incoming);
      at += textLength(line) + 1;
      this.push(line);
    }
    if (lines.length > 0) {
      this.tail = null;
      this.tailShown = false;
    }
    if (at !== done || (done > 0 && job.code.charCodeAt(done - 1) !== 0x0a)) return false;
    this.done = done;
    this.doneText = job.code.slice(0, done);
    return true;
  }

  private push(line: CodeLine): void {
    const last = this.chunks[this.chunks.length - 1];
    // A new outer array and a new open chunk on every line: a view already handed out never changes.
    if (last === undefined || last.length >= CODE_CHUNK_LINES) this.chunks = [...this.chunks, [line]];
    else this.chunks = [...this.chunks.slice(0, -1), [...last, line]];
    this.lines += 1;
    this.tokens += line.length;
  }

  /** Finished line `index`. */
  private lineOf(index: number): CodeLine {
    return this.chunks[Math.floor(index / CODE_CHUNK_LINES)]?.[index % CODE_CHUNK_LINES] ?? [];
  }

  /** The finished lines a view draws: whole chunks, then the start of the next one. */
  private shownChunks(): readonly (readonly CodeLine[])[] {
    const whole = Math.floor(this.shown / CODE_CHUNK_LINES);
    const out = this.chunks.slice(0, whole);
    const part = this.shown % CODE_CHUNK_LINES;
    const open = this.chunks[whole];
    if (part > 0 && open !== undefined) out.push(open.slice(0, part));
    return out;
  }

  /** An open last line that waits for room in a frame (one with more tokens is drawn plain). */
  private tailWaits(): boolean {
    return !this.tailShown && this.tail !== null && this.tail.tokens.length <= TAIL_TOKENS;
  }

  /** Whether lines wait for room in a frame. */
  private pending(): boolean {
    return this.shown < this.lines || this.tailWaits();
  }

  /**
   * Shows more finished lines, then the open last line, as far as this frame has room; true when it showed more. A
   * line the last view already drew at the same place costs nothing: React keeps its nodes.
   */
  private reveal(): boolean {
    let more = false;
    while (this.shown < this.lines) {
      const line = this.lineOf(this.shown);
      if (line !== this.previous?.lines[this.shown] && !spend(line.length)) return more;
      this.shownAt += textLength(line) + 1;
      this.shown += 1;
      more = true;
    }
    if (this.tail === null || !this.tailWaits() || !spend(this.tail.tokens.length)) return more;
    this.tailShown = true;
    return true;
  }

  /** Starts the pass over; what is drawn stays until the new pass reaches it. */
  private restart(): void {
    this.previous = this.drawn();
    this.epoch += 1;
    this.chunks = [];
    this.lines = 0;
    this.tokens = 0;
    this.done = 0;
    this.doneText = '';
    this.tail = null;
    this.stop = null;
    this.shown = 0;
    this.shownAt = 0;
    this.tailShown = false;
    this.sent = null;
  }

  /** The last view, line by line with each line's text. */
  private drawn(): Drawn | null {
    const last = this.last;
    if (last === null) return this.previous;
    const lines = last.drawn.chunks.flat();
    const texts: string[] = [];
    let at = 0;
    for (let i = 0; i < lines.length; i += 1) {
      const feed = last.code.indexOf('\n', at);
      if (feed === -1) break;
      texts.push(last.code.slice(at, feed));
      at = feed + 1;
    }
    const tail = last.drawn.tail;
    const tailText = last.code.slice(at, last.code.length - last.drawn.rest.length);
    return { lines, texts, tail: tail === null ? null : { text: tailText, tokens: tail } };
  }

  /** The tokens to draw for line `index` of the text, `text`, before the worker has read it; null for plain. */
  private guess(index: number, text: string, source: Drawn | null, own: boolean): CodeLine | null {
    if (own && index === this.lines && this.tail !== null && this.tailShown) {
      return reshape(this.tail.tokens, this.tail.text, text);
    }
    if (source === null) return null;
    const line = source.lines[index];
    const before = source.texts[index];
    if (line !== undefined && before !== undefined) return reshape(line, before, text);
    if (index === source.lines.length && source.tail !== null)
      return reshape(source.tail.tokens, source.tail.text, text);
    return null;
  }

  private build(code: string): CodeView {
    const extend = code.startsWith(this.doneText);
    const full = this.shown >= this.lines;
    let chunks: readonly (readonly CodeLine[])[] = [];
    let at = 0;
    let index = 0;
    // Without a worker nothing drawn now would ever be checked.
    const guessing = phase !== 'off';
    let source = guessing ? this.previous : null;
    if (extend) {
      chunks = full ? this.chunks : this.shownChunks();
      at = full ? this.done : this.shownAt;
      index = full ? this.lines : this.shown;
      if (full && this.stop !== null) return { chunks, tail: null, rest: code.slice(at) };
      const tail = this.tailShown ? this.tail : null;
      if (full && !guessing && tail !== null && tail.tokens.length <= TAIL_TOKENS && code.slice(at) === tail.text) {
        return { chunks, tail: tail.tokens, rest: '' };
      }
    } else if (guessing) {
      source = this.drawn();
    }
    const own = extend && full && guessing;
    const extra: CodeLine[] = [];
    let tail: CodeLine | null = null;
    while (at < code.length) {
      const feed = code.indexOf('\n', at);
      const text = feed === -1 ? code.slice(at) : code.slice(at, feed);
      const line = this.guess(index, text, source, own);
      if (line === null) break;
      if (feed === -1) {
        if (line.length > TAIL_TOKENS) break;
        tail = line;
        at = code.length;
        break;
      }
      extra.push(line);
      at = feed + 1;
      index += 1;
    }
    if (extra.length > 0) chunks = appendLines(chunks, extra);
    return { chunks, tail, rest: code.slice(at) };
  }

  private soon(ms: number): void {
    this.timer ??= setTimeout(() => {
      this.flush();
    }, ms);
  }

  /** Draws what came, as far as this frame has room: the rest in later frames. */
  private flush(): void {
    if (this.timer !== undefined) clearTimeout(this.timer);
    this.timer = undefined;
    if (!this.closed) this.reveal();
    this.redraw();
  }

  private redraw(): void {
    if (!this.pending()) {
      if (this.previous !== null && !jobs.has(this.id)) this.previous = null;
    } else if (!this.closed) later(this);
    this.revision += 1;
    for (const listener of this.listeners) listener();
  }

  /** Keeps this pass for a later session of the same text, in place of this session's earlier entry. */
  private remember(code: string): void {
    forget(this.settled);
    this.settled = null;
    const tokens = this.tokens + (this.tail?.tokens.length ?? 0);
    if (code.length > RECENT_BLOCK_CHARS || tokens > RECENT_BLOCK_TOKENS) return;
    this.settled = {
      grammar: this.grammar,
      ownText: this.ownText,
      code,
      chunks: this.chunks,
      lines: this.lines,
      tokens: this.tokens,
      done: this.done,
      tail: this.tail,
      stop: this.stop,
    };
    keep(this.settled);
  }

  /** Takes over a settled pass of the same text: what this frame has room for at once, the rest in later frames. */
  private adopt(code: string): void {
    for (const entry of recent) {
      if (entry.grammar !== this.grammar || entry.ownText !== this.ownText || entry.code !== code) continue;
      this.chunks = [...entry.chunks];
      this.lines = entry.lines;
      this.tokens = entry.tokens;
      this.done = entry.done;
      this.doneText = code.slice(0, entry.done);
      this.tail = entry.tail;
      this.stop = entry.stop;
      this.shown = 0;
      this.shownAt = 0;
      this.tailShown = false;
      this.reveal();
      this.sent = code;
      forget(entry);
      keep(entry);
      this.settled = entry;
      return;
    }
  }
}
