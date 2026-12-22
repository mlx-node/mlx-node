/**
 * One background run of Personal on the agent, from a new hidden session to its end. The app writes its messages and a
 * page may stand behind them, so nothing in them is an address the run may open or a file the agent reads. A run asks
 * for one checked value; a turn that ended without it, and that nobody stopped, gets one more question.
 */

import type { UpdateLine } from '../../agent-sessions/transcript.js';
import { awakeTimer } from '../../personal/awake-timer.js';
import { firstJsonObject } from '../../personal/json-text.js';
import type { HostRunEnd, HostRunInput, RunHost } from '../../personal/ports.js';
import type { PersonalSource } from '../../personal/types.js';
import { withoutFileMarks } from '../file-marks.js';
import { needleList, redactText } from '../redact.js';
import type { TurnOutcome } from '../types.js';
import type { WebResult } from '../web/result-text.js';
import { AgentHostError, chatFailure, type AgentHost, type RunTap, type TurnResult } from './agent-host.js';

/** From the new session to its first prompt: the engine reads a model from the disk in it. */
export const RUN_START_MAX_MS = 10 * 60_000;
const PAGES_MAX = 200;

/** A turn that ended like this can still give its value: the session is whole, and nobody stopped it. */
const ASKS_AGAIN: ReadonlySet<TurnOutcome> = new Set<TurnOutcome>([
  'completed',
  'output-limit',
  'tool-loop',
  'tool-refused',
]);

/** What a run said and which pages it saw. */
class RunWatch implements RunTap {
  private readonly pages = new Map<string, PersonalSource>();
  private answer = '';
  private readonly step: (tool: string) => void;

  constructor(step: (tool: string) => void) {
    this.step = step;
  }

  onUpdate(line: UpdateLine): void {
    if (line.xai || line.update.sessionUpdate !== 'agent_message_chunk') return;
    const { content } = line.update;
    if (typeof content !== 'object' || content === null) return;
    const { type, text } = content as { type?: unknown; text?: unknown };
    if (type === 'text' && typeof text === 'string') this.answer += text;
  }

  onWebResult(result: WebResult): void {
    if (result.kind === 'search') for (const { url, title } of result.results) this.saw(url, title);
    if (result.kind === 'page') this.saw(result.url, result.title);
  }

  /** What stood before a call was about the call, not the answer. */
  onStep(tool: string): void {
    this.answer = '';
    this.step(tool);
  }

  /** The text since the last call, taken once. */
  takeAnswer(): string {
    const answer = this.answer.trim();
    this.answer = '';
    return answer;
  }

  sources(): PersonalSource[] {
    return [...this.pages.values()];
  }

  private saw(url: string, title: string): void {
    const known = this.pages.get(url);
    if (known === undefined && this.pages.size >= PAGES_MAX) return;
    if (known === undefined || known.title === '') this.pages.set(url, { title, url });
  }
}

/** One run's clock: a time for the start, then the run's own from its first prompt on. A sleep counts for neither. */
class RunClock {
  timedOut = false;
  private stopTimer: () => void;
  private sent = false;

  constructor(
    private readonly maxMs: number,
    private readonly over: () => void,
  ) {
    this.stopTimer = awakeTimer(RUN_START_MAX_MS, over);
  }

  promptSent(): void {
    if (this.sent) return;
    this.sent = true;
    this.stopTimer();
    this.stopTimer = awakeTimer(this.maxMs, () => {
      this.timedOut = true;
      this.over();
    });
  }

  stop(): void {
    this.stopTimer();
  }
}

/** One turn of a run and what it said after its last call. */
interface Said {
  turn: TurnResult;
  text: string;
}

/** Which of two answers is the run's: one that holds the value as text, else the longer. */
function answerOf(first: Said, second: Said, schema: HostRunInput['schema']): Said {
  const keys = Array.isArray(schema.required) ? schema.required : [];
  const hasValue = (said: Said): boolean =>
    firstJsonObject(said.text, (value) => keys.every((key) => Object.hasOwn(value, key))) !== null;
  if (hasValue(second)) return second;
  if (hasValue(first)) return first;
  // Of a turn that was cut at a call only the words before that call are left.
  const wasCut = first.turn.outcome === 'tool-loop' || first.turn.outcome === 'tool-refused';
  if (wasCut && second.text !== '') return second;
  // The report may stand in the first answer, with a word about it in the second.
  return second.text.length > first.text.length ? second : first;
}

export class PersonalRuns implements RunHost {
  constructor(
    private readonly host: AgentHost,
    /** Provider keys and tokens: no answer carries one. */
    private readonly needles: () => string[],
  ) {}

  async run(input: HostRunInput): Promise<HostRunEnd> {
    const watch = new RunWatch((tool) => input.onStep(tool));
    if (input.signal.aborted) return this.ended(null, watch, { outcome: 'cancelled' });
    let sessionId: string;
    let web: boolean;
    try {
      const created = await this.host.createSession({
        modelId: input.modelId,
        addresses: input.addresses,
        // Nobody may be there: a key that 1Password has to ask for is not read.
        unlinkedOnly: true,
        run: { runId: input.runId, system: input.system, web: input.web, maxTurns: input.maxTurns, tap: watch },
      });
      ({ sessionId, web } = created);
    } catch (error) {
      if (input.signal.aborted) return this.ended(null, watch, { outcome: 'cancelled' });
      return this.ended(null, watch, { error: codeOf(error) });
    }
    try {
      if (input.web && !web) return this.ended(sessionId, watch, { error: 'no-web' });
      input.onSession(sessionId);
      return await this.ask(sessionId, input, watch);
    } catch (error) {
      return this.ended(sessionId, watch, { error: codeOf(error) });
    } finally {
      await this.host.closeSession(sessionId).catch(() => {});
    }
  }

  private async ask(sessionId: string, input: HostRunInput, watch: RunWatch): Promise<HostRunEnd> {
    const clock = new RunClock(input.maxMs, () => this.host.expireRun(sessionId));
    const stop = (): void => void this.host.cancel(sessionId);
    input.signal.addEventListener('abort', stop, { once: true });
    try {
      const first = await this.turn(sessionId, input.prompt, input, clock);
      if (first.unsent === true) {
        const outcome = input.signal.aborted ? 'cancelled' : 'not-started';
        // The start's own clock ran out: the engine did not bring the model.
        const error = first.failure?.code ?? (outcome === 'cancelled' ? null : 'model-load-failed');
        return this.ended(sessionId, watch, { outcome, error });
      }
      let last = first;
      let said: Said = { turn: first, text: watch.takeAnswer() };
      const open = first.value === undefined && first.outcome !== undefined && ASKS_AGAIN.has(first.outcome);
      if (open && !clock.timedOut && !input.signal.aborted) {
        const second = await this.turn(sessionId, input.askAgain, input, clock);
        said = answerOf(said, { turn: second, text: watch.takeAnswer() }, input.schema);
        if (second.unsent !== true) last = second;
      }
      const { text } = said;
      let cut: HostRunEnd['cut'] = null;
      if (clock.timedOut) cut = 'time';
      else if (said.turn.stepsSpent === true || last.stepsSpent === true) cut = 'steps';
      // The limit cut the second question only: the answer before it is whole.
      const isWhole = cut !== null && said.turn === first && first.outcome === 'completed' && text !== '';
      if (isWhole && last.value === undefined) {
        last = first;
        cut = null;
      }
      const value = last.value ?? null;
      return this.ended(sessionId, watch, {
        outcome: last.outcome ?? 'interrupted',
        value,
        text: value !== null || text === '' ? null : redactText(text, needleList(this.needles())),
        cut: value !== null ? null : cut,
        error: value === null ? (last.failure?.code ?? null) : null,
        tokens: last.totalTokens ?? first.totalTokens ?? null,
      });
    } finally {
      clock.stop();
      input.signal.removeEventListener('abort', stop);
    }
  }

  private async turn(sessionId: string, text: string, input: HostRunInput, clock: RunClock): Promise<TurnResult> {
    if (input.signal.aborted) return { turnId: '', outcome: 'cancelled', unsent: true };
    const sendable = (): boolean => {
      clock.promptSent();
      return true;
    };
    try {
      const load = { modelId: input.modelId, thinking: input.thinking, unlinkedOnly: true };
      const { done } = this.host.startTurn(sessionId, withoutFileMarks(text), load, [], {
        outputSchema: input.schema,
        sendable,
      });
      return await done;
    } catch (error) {
      return { turnId: '', failure: chatFailure(codeOf(error)), unsent: true };
    }
  }

  private ended(sessionId: string | null, watch: RunWatch, end: Partial<HostRunEnd>): HostRunEnd {
    return {
      outcome: 'not-started',
      value: null,
      text: null,
      cut: null,
      error: null,
      tokens: null,
      ...end,
      sessionId,
      pages: watch.sources(),
    };
  }
}

function codeOf(error: unknown): AgentHostError['code'] {
  return error instanceof AgentHostError ? error.code : 'agent-crashed';
}
