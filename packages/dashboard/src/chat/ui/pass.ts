/**
 * The UI pass (docs/intelligent-ui.md section 14): a marker fence's view is built by a second, streamed model call
 * after the turn, on the conversation's own model, with no thinking. One pass runs at a time, and never while a turn
 * of its conversation runs: a turn that starts closes the running pass's request and puts it back in the queue. A
 * round that does not settle gets the error list and runs again, twice at most; then the marker draws "failed" with
 * Try again. The result is app-owned (the ui-state file); it never enters the agent's history.
 */

import { request } from 'node:http';

import { engineUrl } from '../agent/select-model.js';
import { StreamRedactor } from '../redact.js';
import type { UiFenceRef } from './feed.js';
import { UI_PASS_PROMPT } from './prompt.js';
import type { UiError, UiFenceMeta, UiOp, UiPassAsk, UiStoredPass } from './types.js';

export const PASS_MAX_TOKENS = 4096;
/** The engine gets the pass text so far this often while it streams. */
export const PASS_FEED_MS = 33;
/** After a busy answer (409, 429, 503) the round is asked again this much later, {@link PASS_BUSY_TRIES} times. */
export const PASS_BUSY_RETRY_MS = 2_000;
export const PASS_BUSY_TRIES = 3;
/** One round's request is closed after this long. */
export const PASS_ROUND_MAX_MS = 120_000;
/** Repair rounds after the first. */
export const PASS_REPAIRS = 2;
const PASS_TEXT_MAX = 256 * 1024;
const ERROR_BODY_MAX = 4 * 1024;

/** How one streamed call ended. */
export type PassStreamEnd =
  | { kind: 'done' }
  | { kind: 'busy' }
  | { kind: 'failed'; why: string }
  | { kind: 'timeout' }
  | { kind: 'aborted' };

/** Server-sent events, line by line (`event:` and `data:` fields; a blank line ends an event). */
export class SseReader {
  private buffer = '';
  private event = '';
  private data: string[] = [];
  private readonly onEvent: (event: string, data: string) => void;

  constructor(onEvent: (event: string, data: string) => void) {
    this.onEvent = onEvent;
  }

  push(chunk: string): void {
    this.buffer += chunk;
    let start = 0;
    for (;;) {
      const end = this.buffer.indexOf('\n', start);
      if (end === -1) break;
      this.line(this.buffer.slice(start, end));
      start = end + 1;
    }
    this.buffer = this.buffer.slice(start);
  }

  end(): void {
    if (this.buffer !== '') this.line(this.buffer);
    this.buffer = '';
    this.line('');
  }

  private line(raw: string): void {
    const line = raw.endsWith('\r') ? raw.slice(0, -1) : raw;
    if (line === '') {
      if (this.data.length > 0) this.onEvent(this.event, this.data.join('\n'));
      this.event = '';
      this.data = [];
      return;
    }
    if (line.startsWith(':')) return;
    const colon = line.indexOf(':');
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event') this.event = value;
    else if (field === 'data') this.data.push(value);
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * One streamed `POST /v1/messages` to the loopback engine. Resolves; never rejects. `onText` gets each `text_delta`
 * of a `content_block_delta`; only a stream that reaches `message_stop` is `done`.
 */
export function streamMessage(
  target: { url: string; token: string },
  payload: string,
  options: { signal: AbortSignal; maxMs: number; onText: (text: string) => void },
): Promise<PassStreamEnd> {
  const url = engineUrl(target.url, '/v1/messages');
  if (url === null) return Promise.resolve({ kind: 'failed', why: 'engine address is not loopback' });
  if (options.signal.aborted) return Promise.resolve({ kind: 'aborted' });
  return new Promise<PassStreamEnd>((resolve) => {
    let done = false;
    let stopped = false;
    let failed: string | null = null;
    let size = 0;
    const req = request(url, {
      method: 'POST',
      agent: false,
      headers: {
        'x-api-key': target.token,
        'content-type': 'application/json',
        'content-length': Buffer.byteLength(payload),
        accept: 'text/event-stream',
      },
    });
    const finish = (end: PassStreamEnd): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      options.signal.removeEventListener('abort', onAbort);
      req.destroy();
      resolve(end);
    };
    const onAbort = (): void => finish({ kind: 'aborted' });
    const timer = setTimeout(() => finish({ kind: 'timeout' }), options.maxMs);
    options.signal.addEventListener('abort', onAbort, { once: true });
    const reader = new SseReader((event, data) => {
      if (done || stopped || failed !== null) return;
      let parsed: unknown;
      try {
        parsed = JSON.parse(data);
      } catch {
        failed = 'bad event';
        return;
      }
      const type = event !== '' ? event : isRecord(parsed) ? parsed.type : undefined;
      if (type === 'message_stop') stopped = true;
      else if (type === 'error') failed = 'engine error';
      else if (type === 'content_block_delta' && isRecord(parsed) && isRecord(parsed.delta)) {
        const delta = parsed.delta;
        if (delta.type !== 'text_delta' || typeof delta.text !== 'string') return;
        size += delta.text.length;
        if (size > PASS_TEXT_MAX) failed = 'too long';
        else options.onText(delta.text);
      }
    });
    req.on('response', (res) => {
      const status = res.statusCode ?? 0;
      const type = res.headers['content-type'] ?? '';
      if (status !== 200 || !type.includes('text/event-stream')) {
        let read = 0;
        res.on('data', (chunk: Buffer) => {
          read += chunk.length;
          if (read > ERROR_BODY_MAX) res.destroy();
        });
        const end = (): void => {
          if (status === 409 || status === 429 || status === 503) finish({ kind: 'busy' });
          else finish({ kind: 'failed', why: status === 200 ? 'not a stream' : `status ${status}` });
        };
        res.on('end', end);
        res.on('close', end);
        res.on('error', () => {});
        return;
      }
      res.setEncoding('utf8');
      res.on('data', (chunk: string) => {
        reader.push(chunk);
        if (failed !== null) finish({ kind: 'failed', why: failed });
        else if (stopped) finish({ kind: 'done' });
      });
      const end = (): void => {
        reader.end();
        if (failed !== null) finish({ kind: 'failed', why: failed });
        else finish(stopped ? { kind: 'done' } : { kind: 'failed', why: 'stream ended before message_stop' });
      };
      res.on('end', end);
      res.on('close', end);
      res.on('error', () => {});
    });
    req.on('error', () => finish({ kind: 'failed', why: 'socket' }));
    req.end(payload);
  });
}

/** The user message of a pass: the end of the answer, then the marker's request. */
export function passRequest(ask: Pick<UiPassAsk, 'intent' | 'data' | 'context'>): string {
  const request = `Request: ${JSON.stringify({ intent: ask.intent, data: ask.data })}`;
  return ask.context.trim() === '' ? request : `The end of the answer:\n${ask.context}\n\n${request}`;
}

/** The repair message: one line per error of the block. */
export function repairText(errors: readonly UiError[]): string {
  const lines =
    errors.length === 0
      ? ['- The block has no tag to draw.']
      : errors.map((e) => `- line ${e.line}, column ${e.col}, ${e.code}: ${e.message}`);
  return `Your ui block had these errors:\n${lines.join('\n')}\nWrite the whole block again, fixed. Only the fence.`;
}

export function passBody(model: string, messages: ReadonlyArray<{ role: 'user' | 'assistant'; content: string }>) {
  return JSON.stringify({
    model,
    max_tokens: PASS_MAX_TOKENS,
    stream: true,
    thinking: { type: 'disabled' },
    system: UI_PASS_PROMPT,
    messages,
  });
}

/** What a pass reads and writes of its conversation's feed. */
export interface PassFeed {
  ask(ref: UiFenceRef): UiPassAsk | null;
  pass(ref: UiFenceRef, text: string, done: boolean, last?: boolean): UiOp[];
  passFailed(ref: UiFenceRef, reason: string): UiOp[];
  meta(ref: UiFenceRef): UiFenceMeta | null;
  storePass(key: string, pass: UiStoredPass): void;
}

/** The conversation's feed, kept open until `release`, and how its ops reach the clients that draw it. */
export interface PassHold {
  feed: PassFeed;
  publish(ops: UiOp[]): void;
  release(): void;
}

export interface UiPassRunnerDeps {
  /** The conversation's feed, held; null when the conversation is gone or the UI is off. */
  hold(conversationId: string): Promise<PassHold | null>;
  /** The engine's address and token; null when no engine runs. */
  target(): Promise<{ url: string; token: string } | null>;
  /** The conversation's current model; null when it is gone. */
  model(conversationId: string): string | null;
  /** A turn of the conversation runs (or starts). */
  busy(conversationId: string): boolean;
  /** The transcript's redaction needles (`needleList`): the pass text is redacted as an answer is. */
  needles?: () => readonly string[];
  /** {@link UiPassRunner.workingOn} changed: a pass began, or none follows the one that ended. */
  onWork?: () => void;
  now?: () => number;
  log?: (message: string) => void;
  feedMs?: number;
  busyRetryMs?: number;
  roundMaxMs?: number;
}

interface Job {
  conversationId: string;
  ref: UiFenceRef;
}

interface Running {
  job: Job;
  abort: AbortController;
  /** A turn started: the job goes back to the front of the queue. */
  again: boolean;
}

function sameJob(a: Job, conversationId: string, key: string): boolean {
  return a.conversationId === conversationId && a.ref.key === key;
}

export class UiPassRunner {
  private readonly deps: UiPassRunnerDeps;
  private readonly feedMs: number;
  private readonly busyRetryMs: number;
  private readonly roundMaxMs: number;
  private queue: Job[] = [];
  private running: Running | null = null;
  private closed = false;

  constructor(deps: UiPassRunnerDeps) {
    this.deps = deps;
    this.feedMs = deps.feedMs ?? PASS_FEED_MS;
    this.busyRetryMs = deps.busyRetryMs ?? PASS_BUSY_RETRY_MS;
    this.roundMaxMs = deps.roundMaxMs ?? PASS_ROUND_MAX_MS;
  }

  /** The conversation whose view the model builds now; null while no pass runs. */
  get workingOn(): string | null {
    return this.running?.job.conversationId ?? null;
  }

  /** The marker's pass runs now. */
  isRunning(conversationId: string, key: string): boolean {
    return this.running !== null && sameJob(this.running.job, conversationId, key);
  }

  isQueued(conversationId: string, key: string): boolean {
    return this.queue.some((job) => sameJob(job, conversationId, key));
  }

  /**
   * Queues the marker's pass (once); it starts when no pass runs and its conversation runs no turn. One queued already
   * is tried again.
   */
  enqueue(conversationId: string, ref: UiFenceRef): void {
    if (this.closed || this.isRunning(conversationId, ref.key)) return;
    if (!this.isQueued(conversationId, ref.key)) {
      this.queue.push({ conversationId, ref: { entry: ref.entry, ordinal: ref.ordinal, key: ref.key } });
    }
    this.kick();
  }

  /** A turn of the conversation starts: its running pass is closed and waits in the queue again. */
  turnStarted(conversationId: string): void {
    const running = this.running;
    if (running === null || running.job.conversationId !== conversationId || running.abort.signal.aborted) return;
    running.again = true;
    running.abort.abort();
  }

  /** A turn ended (or the conversation is free again): a waiting pass may start. */
  kick(): void {
    if (this.closed || this.running !== null) return;
    const at = this.queue.findIndex((job) => !this.deps.busy(job.conversationId));
    if (at === -1) return;
    const [job] = this.queue.splice(at, 1);
    const running: Running = { job: job!, abort: new AbortController(), again: false };
    this.running = running;
    this.deps.onWork?.();
    void this.run(running);
  }

  /** The conversation is deleted: its passes go. */
  forget(conversationId: string): void {
    this.queue = this.queue.filter((job) => job.conversationId !== conversationId);
    if (this.running?.job.conversationId === conversationId) this.running.abort.abort();
  }

  close(): void {
    this.closed = true;
    this.queue = [];
    this.running?.abort.abort();
  }

  private async run(running: Running): Promise<void> {
    const { job, abort } = running;
    let hold: PassHold | null = null;
    try {
      hold = await this.deps.hold(job.conversationId);
      if (hold !== null && !abort.signal.aborted) await this.rounds(job, hold, abort.signal);
    } catch {
      this.deps.log?.('ui pass failed');
    } finally {
      hold?.release();
      if (this.running === running) this.running = null;
      if (running.again && !this.closed) this.queue.unshift(job);
      queueMicrotask(() => {
        this.kick();
        if (this.running === null && !this.closed) this.deps.onWork?.();
      });
    }
  }

  private async rounds(job: Job, hold: PassHold, signal: AbortSignal): Promise<void> {
    const { feed } = hold;
    const ask = feed.ask(job.ref);
    if (ask === null) return;
    const model = this.deps.model(job.conversationId);
    if (model === null) return;
    const messages: Array<{ role: 'user' | 'assistant'; content: string }> = [
      { role: 'user', content: passRequest(ask) },
    ];
    let busy = 0;
    let round = 0;
    for (;;) {
      const target = await this.deps.target();
      if (signal.aborted) return;
      if (target === null) return this.fail(job, hold, '', round, model, 'no engine');
      const redactor = new StreamRedactor(this.deps.needles?.() ?? []);
      let text = '';
      let fed = '';
      const tick = setInterval(() => {
        if (text === fed) return;
        fed = text;
        hold.publish(feed.pass(job.ref, text, false));
      }, this.feedMs);
      let end: PassStreamEnd;
      try {
        end = await streamMessage(target, passBody(model, messages), {
          signal,
          maxMs: this.roundMaxMs,
          onText: (part) => {
            text += redactor.push(part);
          },
        });
      } finally {
        clearInterval(tick);
      }
      if (end.kind === 'aborted' || signal.aborted) return;
      text += redactor.flush();
      if (end.kind === 'busy') {
        if (busy >= PASS_BUSY_TRIES) return this.fail(job, hold, text, round, model, 'engine busy');
        busy += 1;
        if (!(await this.wait(this.busyRetryMs, signal))) return;
        continue;
      }
      if (end.kind !== 'done')
        return this.fail(job, hold, text, round + 1, model, end.kind === 'failed' ? end.why : 'timeout');
      hold.publish(feed.pass(job.ref, text, true, round >= PASS_REPAIRS));
      const meta = feed.meta(job.ref);
      if (meta?.key !== job.ref.key) return;
      if (meta.status === 'settled') {
        feed.storePass(job.ref.key, { text, status: 'settled', rounds: round + 1, model, at: this.now() });
        return;
      }
      if (round >= PASS_REPAIRS) return this.fail(job, hold, text, round + 1, model, 'repairs failed');
      messages.push({ role: 'assistant', content: text }, { role: 'user', content: repairText(meta.errors) });
      round += 1;
    }
  }

  /**
   * A rewind may have cut the fence while the pass ran: nothing is stored for a fence that is gone. The engine gets
   * the stored text before the failure, so the failed view is the one a reload draws from the stored text.
   */
  private fail(job: Job, hold: PassHold, text: string, rounds: number, model: string, why: string): void {
    if (hold.feed.meta(job.ref)?.key !== job.ref.key) return;
    hold.feed.storePass(job.ref.key, { text, status: 'failed', rounds, model, at: this.now() });
    hold.publish([...hold.feed.pass(job.ref, text, false), ...hold.feed.passFailed(job.ref, why)]);
  }

  private now(): number {
    return (this.deps.now ?? Date.now)();
  }

  private wait(ms: number, signal: AbortSignal): Promise<boolean> {
    if (signal.aborted) return Promise.resolve(false);
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        signal.removeEventListener('abort', onAbort);
        resolve(true);
      }, ms);
      const onAbort = (): void => {
        clearTimeout(timer);
        resolve(false);
      };
      signal.addEventListener('abort', onAbort, { once: true });
    });
  }
}
