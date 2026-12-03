/**
 * "Ask the model to check" on the transport thread: the scan's text, with every finding already replaced, goes to a
 * chat model the engine holds now, in parts that fit its context window. No tools, no hooks, nothing in the
 * conversation. A check is a job the page polls (an RPC call gives up after 30 s) and cancels when the sheet closes.
 */

import { randomUUID } from 'node:crypto';

import type { MessageAnswer } from '../chat/agent/select-model.js';
import { checkParts, checkPrompt, CHECK_SYSTEM, readCheckAnswer } from './model-check-text.js';
import { EXTRA_MAX, type ExportCheckRow, type ExportCheckState } from './types.js';

/** Tokens a part's answer may take; an answer cut there is an error. */
export const CHECK_ANSWER_TOKENS = 2048;
/** Tokens of the instructions and the fence around a part. */
const CHECK_PROMPT_TOKENS = 512;
/** Characters per token for the budget: low, so a part fits a tokenizer that packs less. */
const CHARS_PER_TOKEN = 2.5;
/** The share of the window left for the part, as margin. */
const WINDOW_SHARE = 0.75;
/** The window when the engine names none. */
const DEFAULT_WINDOW = 32_768;
/** At most this many parts are sent; the rest of the text is not checked, and the sheet says how much was. */
export const CHECK_PARTS_MAX = 6;
const PART_MAX_MS = 600_000;
const JOBS_KEPT = 4;
const JOB_TTL_MS = 30 * 60 * 1000;

/** The engine and the chat models it holds now, with their windows. */
export interface CheckEngine {
  url: string;
  token: string;
  /** Chat models in memory now, by name. */
  resident: readonly string[];
  windows: ReadonlyMap<string, number | null>;
}

export interface ModelCheckDeps {
  engine: () => Promise<CheckEngine | null>;
  /**
   * The scan's redacted transcripts (cut at a cap), their whole length before the cut, and the session's model;
   * `expired` when the worker no longer holds the scan.
   */
  text: (
    sessionId: string,
    snapshot: string,
  ) => Promise<{ text: string; total: number; model: string | null } | 'expired'>;
  send: (
    target: { url: string; token: string },
    payload: string,
    options: { maxMs: number; signal: AbortSignal },
  ) => Promise<MessageAnswer>;
  now?: () => number;
}

/** The session's model when the engine holds it, else the first chat model it holds; null with none. */
export function checkModel(engine: CheckEngine | null, sessionModel: string | null): string | null {
  if (engine === null) return null;
  if (sessionModel !== null && engine.resident.includes(sessionModel)) return sessionModel;
  return engine.resident[0] ?? null;
}

/** Characters of one part for a model with `window` tokens. */
export function partChars(window: number | null): number {
  const tokens = (window ?? DEFAULT_WINDOW) * WINDOW_SHARE - CHECK_ANSWER_TOKENS - CHECK_PROMPT_TOKENS;
  return Math.max(2_000, Math.floor(tokens * CHARS_PER_TOKEN));
}

/** Why a part has no usable answer, in the sheet's words. */
function failure(answer: Exclude<MessageAnswer, { text: string }>): string {
  switch (answer) {
    case 'auth':
      return 'The engine refused the app’s token.';
    case 'busy':
      return 'The engine is busy. Try again in a moment.';
    case 'socket':
      return 'The engine does not answer.';
    case 'timeout':
      return 'The model did not answer in time.';
    case 'aborted':
      return 'Stopped.';
    default:
      return 'The engine could not answer.';
  }
}

interface Job {
  id: string;
  sessionId: string;
  at: number;
  state: ExportCheckState;
  stop: AbortController;
}

/** One model check per call of `start`; the newest few are kept for half an hour. */
export class ModelChecks {
  private readonly deps: ModelCheckDeps;
  private readonly jobs = new Map<string, Job>();

  constructor(deps: ModelCheckDeps) {
    this.deps = deps;
  }

  private now(): number {
    return (this.deps.now ?? Date.now)();
  }

  /** Starts a check of the scan `snapshot`; null when no chat model is loaded. */
  async start(sessionId: string, snapshot: string): Promise<{ check: string } | null | 'expired'> {
    const [engine, source] = await Promise.all([this.deps.engine(), this.deps.text(sessionId, snapshot)]);
    if (source === 'expired') return 'expired';
    const model = checkModel(engine, source.model);
    if (engine === null || model === null) return null;
    this.prune();
    const job: Job = {
      id: randomUUID(),
      sessionId,
      at: this.now(),
      state: { state: 'running', model, done: 0, parts: 0 },
      stop: new AbortController(),
    };
    this.jobs.set(job.id, job);
    void this.run(job, engine, model, source.text, source.total);
    return { check: job.id };
  }

  get(sessionId: string, id: string): ExportCheckState | null {
    const job = this.jobs.get(id);
    return job === undefined || job.sessionId !== sessionId ? null : job.state;
  }

  cancel(sessionId: string, id: string): boolean {
    const job = this.jobs.get(id);
    if (job === undefined || job.sessionId !== sessionId) return false;
    job.stop.abort();
    this.jobs.delete(id);
    return true;
  }

  close(): void {
    for (const job of this.jobs.values()) job.stop.abort();
    this.jobs.clear();
  }

  private prune(): void {
    const now = this.now();
    for (const [id, job] of this.jobs) {
      if (now - job.at > JOB_TTL_MS) {
        job.stop.abort();
        this.jobs.delete(id);
      }
    }
    while (this.jobs.size >= JOBS_KEPT) {
      const oldest = this.jobs.values().next().value;
      if (oldest === undefined) break;
      oldest.stop.abort();
      this.jobs.delete(oldest.id);
    }
  }

  private async run(job: Job, engine: CheckEngine, model: string, text: string, total: number): Promise<void> {
    const cut = checkParts(text, partChars(engine.windows.get(model) ?? null), CHECK_PARTS_MAX);
    const parts = cut.parts;
    // The share of all the transcripts, not of the capped text.
    const checked = total <= 0 ? 1 : Math.min(1, (cut.checked * text.length) / total);
    const rows: ExportCheckRow[] = [];
    const seen = new Set<string>();
    for (const [index, part] of parts.entries()) {
      if (job.stop.signal.aborted) return;
      job.state = { state: 'running', model, done: index, parts: parts.length };
      const payload = JSON.stringify({
        model,
        max_tokens: CHECK_ANSWER_TOKENS,
        temperature: 0,
        stream: false,
        thinking: { type: 'disabled' },
        system: CHECK_SYSTEM,
        messages: [{ role: 'user', content: checkPrompt(part, index, parts.length) }],
      });
      const answer = await this.deps.send(engine, payload, { maxMs: PART_MAX_MS, signal: job.stop.signal });
      if (job.stop.signal.aborted) return;
      if (typeof answer === 'string') {
        job.state = { state: 'failed', model, message: failure(answer) };
        return;
      }
      if (answer.stopReason !== 'end_turn' && answer.stopReason !== 'stop_sequence') {
        job.state = { state: 'failed', model, message: 'The model’s answer was cut off.' };
        return;
      }
      const found = readCheckAnswer(answer.text);
      if (found === null) {
        job.state = { state: 'failed', model, message: 'The model did not answer in the asked form.' };
        return;
      }
      for (const row of found) {
        const key = `${row.kind}\u0000${row.text}`;
        if (seen.has(key)) continue;
        seen.add(key);
        if (rows.length < EXTRA_MAX) rows.push(row);
      }
    }
    job.state = { state: 'done', model, rows, share: checked };
  }
}
