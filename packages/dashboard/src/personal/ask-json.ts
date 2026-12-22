/**
 * The app's own questions to the chat model: one at a time, no tools, no stream, a JSON object back. The engine cannot
 * hold a model to a form, so the form is asked for in the text and checked here, with one second try.
 */

import { randomUUID } from 'node:crypto';

import type { MessageAnswer, MessageRefusal } from '../chat/agent/select-model.js';
import type { AskGate } from './engine-gate.js';
import { charsFor, firstJsonObject } from './json-text.js';
import type { Asker, AskInput, AskResult, AskWhy } from './ports.js';

/**
 * No served model has this name, so the engine answers with the chat model in memory. With a real name a question that
 * crosses the user's change of model would load the old one again.
 */
export const SIDE_CALL_MODEL = 'portato-personal';
/** Families that always think take up to this many tokens of `max_tokens` with thinking off. */
const THINK_TOKENS = 256;
/** Tokens of the message frames around the texts. */
const FRAME_TOKENS = 512;
/** The window when no agent has listed the model yet. */
const DEFAULT_WINDOW = 32_768;
/** The share of the window a question may fill: the count of its tokens is a guess. */
const WINDOW_SHARE = 0.75;
const ASK_MAX_MS = 180_000;
/** Added when the question loads the model first. */
const LOAD_MAX_MS = 900_000;
/** The engine's live file can name a request this long after it ended. */
const OWN_LINGER_MS = 5_000;

const AGAIN = 'That is not the asked JSON object. Answer again with only the JSON object, in the asked form.';

export interface AskerDeps {
  gate: (need: AskInput<unknown>['need'], mayLoad: boolean) => Promise<AskGate>;
  /** `sendMessage` of `chat/agent/select-model.ts`. */
  send: (
    target: { url: string; token: string },
    payload: string,
    options: { maxMs: number; signal: AbortSignal; session: string },
  ) => Promise<MessageAnswer | MessageRefusal>;
  /** Shared with the gate: our own requests do not hold us back. */
  own: Set<string>;
}

export class LocalAsker implements Asker {
  private tail: Promise<unknown> = Promise.resolve();
  private running: { stop: AbortController; why: 'yielded' | 'closed' } | null = null;
  /** Moves with each `stop`: a question asked before it never starts. */
  private life = 0;

  constructor(private readonly deps: AskerDeps) {}

  ask<T>(input: AskInput<T>): Promise<AskResult<T>> {
    const life = this.life;
    const answer = this.tail.then(() => (life === this.life ? this.run(input) : refused('closed')));
    this.tail = answer;
    return answer;
  }

  /** A question is on its way to the engine or answered now. */
  isAsking(): boolean {
    return this.running !== null;
  }

  /** The user types, or a turn of theirs starts: the running question ends now. */
  yieldToUser(): void {
    this.end('yielded');
  }

  /** Ends the running question and drops the waiting ones; resolves when nothing of them is left. */
  async stop(): Promise<void> {
    this.life++;
    this.end('closed');
    await this.tail;
  }

  private end(why: 'yielded' | 'closed'): void {
    if (this.running === null || this.running.stop.signal.aborted) return;
    this.running.why = why;
    this.running.stop.abort();
  }

  private async run<T>(input: AskInput<T>): Promise<AskResult<T>> {
    // Before the first wait: a key pressed while the gate reads ends it too.
    const running = { stop: new AbortController(), why: 'closed' as 'yielded' | 'closed' };
    this.running = running;
    const session = randomUUID();
    this.deps.own.add(session);
    const signal =
      input.signal === undefined ? running.stop.signal : AbortSignal.any([running.stop.signal, input.signal]);
    try {
      return await this.exchange(input, session, signal, () => refused(running.why));
    } catch {
      return refused('engine');
    } finally {
      this.running = null;
      setTimeout(() => this.deps.own.delete(session), OWN_LINGER_MS).unref();
    }
  }

  private async exchange<T>(
    input: AskInput<T>,
    session: string,
    signal: AbortSignal,
    ended: () => AskResult<T>,
  ): Promise<AskResult<T>> {
    if (signal.aborted) return ended();
    const gate = await this.deps.gate(input.need, input.mayLoad === true);
    if (signal.aborted) return ended();
    if (!gate.free) return refused('not-free');
    if (!fits(input, gate.window)) return refused('too-long');
    const maxMs = (input.maxMs ?? ASK_MAX_MS) + (gate.loads ? LOAD_MAX_MS : 0);
    const messages = [{ role: 'user', content: input.user }];
    for (let attempt = 0; ; attempt++) {
      const payload = JSON.stringify({
        model: gate.loads ? gate.modelId : SIDE_CALL_MODEL,
        max_tokens: input.maxTokens + THINK_TOKENS,
        temperature: 0,
        stream: false,
        thinking: { type: 'disabled' },
        system: input.system,
        messages,
      });
      const answer = await this.deps.send(gate, payload, { maxMs, signal, session });
      if (signal.aborted) return ended();
      const failure = failureOf(answer);
      if (failure !== null) return refused(failure);
      const { text } = answer as { text: string };
      const raw = firstJsonObject(text);
      const value = raw === null ? null : input.read(raw);
      if (value !== null) return { ok: true, value, model: gate.modelId };
      if (attempt === 1) return refused('not-json');
      // At temperature 0 the same question has the same answer, so the second one says what was wrong.
      messages.push({ role: 'assistant', content: text.trim() === '' ? '{}' : text }, { role: 'user', content: AGAIN });
    }
  }
}

function refused(why: AskWhy): { ok: false; why: AskWhy } {
  return { ok: false, why };
}

/** The question and its answer stay inside the window, with room for a second try left out: that one is short. */
function fits(input: AskInput<unknown>, window: number | null): boolean {
  const room = (window ?? DEFAULT_WINDOW) * WINDOW_SHARE - input.maxTokens - THINK_TOKENS - FRAME_TOKENS;
  const text = input.system + input.user;
  return text.length <= charsFor(room, text);
}

function failureOf(answer: MessageAnswer | MessageRefusal): AskWhy | null {
  if (typeof answer === 'string') return answer === 'busy' || answer === 'timeout' ? answer : 'engine';
  if ('status' in answer) return answer.status === 400 ? 'too-long' : 'engine';
  return answer.stopReason === 'end_turn' || answer.stopReason === 'stop_sequence' ? null : 'cut-off';
}

// ---- For the callers ---------------------------------------------------------------------------------------------

/** The parts of its texts a caller sends when the model's window is too small for all of it. */
const SHARES = [1, 0.5, 0.25];

/** Asks with less text as long as the answer is `too-long`. `make` builds the question for a share of the text. */
export async function askWithLess<T>(asker: Asker, make: (share: number) => AskInput<T>): Promise<AskResult<T>> {
  let result: AskResult<T> = refused('too-long');
  for (const share of SHARES) {
    result = await asker.ask(make(share));
    if (result.ok || result.why !== 'too-long') break;
  }
  return result;
}

/** The engine was not to be had, or the user came first: the question itself is good. */
const NOT_ITS_FAULT: ReadonlySet<AskWhy> = new Set(['not-free', 'yielded', 'busy', 'closed', 'engine']);
const WAIT_MS = 30_000;
const WAIT_MAX_MS = 300_000;
/** A text the model cannot answer is asked about twice, not for ever. */
const TRIES = 2;

/** When a caller may ask again after a question without an answer. `about` names what it asks about. */
export class AskAgain {
  private about = '';
  private at = 0;
  private waits = 0;
  private fails = 0;

  mayAsk(about: string, now: number): boolean {
    // A clock that was set back must not hold a question for hours.
    return about !== this.about || now >= this.at || this.at - now > WAIT_MAX_MS;
  }

  /** `give-up`: the model had its tries with this text. */
  failed(about: string, why: AskWhy, now: number): 'later' | 'give-up' {
    if (about !== this.about) {
      this.about = about;
      this.waits = 0;
      this.fails = 0;
    }
    this.at = now + Math.min(WAIT_MAX_MS, WAIT_MS * 2 ** this.waits++);
    if (!NOT_ITS_FAULT.has(why)) this.fails++;
    return this.fails >= TRIES ? 'give-up' : 'later';
  }
}
