/** Messages: what the user does with them, here, in a notification or on a phone. */

import { ApiError } from '../../api/errors.js';
import { capChars } from '../../chat/web/normalize.js';
import { whenAt } from '../day-words.js';
import type { PersonalApi, ThreadPrompt } from '../ports.js';
import { type MessageAnswer, type PersonalMessage, PERSONAL_LIMITS, type When } from '../types.js';
import type { PersonalCore } from './core.js';
import { wireMessage } from './rows.js';
import type { Subject } from './subject.js';

const PAGE = 30;
const PAGE_MAX = 100;
const ANSWERS_KEPT = 5;
const NO_MESSAGE = 'This message is gone.';

export class MessageDesk {
  constructor(private readonly core: PersonalCore) {}

  list({ limit = PAGE, before }: Parameters<PersonalApi['messages']>[0]): ReturnType<PersonalApi['messages']> {
    const most = Math.min(limit, PAGE_MAX);
    const rows = this.core.live().store.messages({ limit: most + 1, before });
    return { messages: rows.slice(0, most).map(wireMessage), hasMore: rows.length > most };
  }

  one(id: string): PersonalMessage {
    const row = this.core.live().store.message(id);
    if (row === null) throw ApiError.notFound(NO_MESSAGE);
    return wireMessage(row);
  }

  read(ids: readonly string[]): void {
    this.core.live().store.readMessages(ids, this.core.now());
    this.over(ids);
  }

  answer(id: string, answer: MessageAnswer, until: When = 'hour'): PersonalMessage {
    const { store } = this.core.live();
    const now = this.core.now();
    const more = answer === 'later' ? { until: whenAt(until, this.core.clock(), this.core.saved.settings.quiet) } : {};
    const row = store.answerMessage(id, answer, now, more);
    if (row === null) throw ApiError.notFound(NO_MESSAGE);
    if (answer === 'quieter') this.lessOf(row.jobId);
    this.over([id]);
    return wireMessage(row);
  }

  /** A change that still waits must not bring the messages back. */
  private lessOf(jobId: string | null): void {
    const { store } = this.core.live();
    const job = jobId === null ? null : store.job(jobId);
    if (job === null || job.proposal === null || job.delivery !== 'brief') return;
    const input = { ...job.proposal.input, delivery: 'brief' as const };
    store.patchJob(job.id, { proposal: { ...job.proposal, input } });
  }

  done(ids: readonly string[]): void {
    const { store } = this.core.live();
    for (const id of ids) store.answerMessage(id, 'done', this.core.now());
    this.over(ids);
  }

  /** The user answered with a message: it closes this one, and the job keeps what they typed for its next run. */
  replied(
    { message, job }: Extract<Subject, { type: 'message' }>,
    typed: string,
    prompt: ThreadPrompt,
    at: number,
  ): void {
    const store = this.core.store();
    const reply = capChars(typed === '' ? prompt.text : typed, PERSONAL_LIMITS.message);
    store.answerMessage(message.id, 'answered', at, { reply });
    const { question } = message;
    // What a run said before its job got the web stays out of the next runs, and an answer to it too.
    if (job !== null && question !== null && typed !== '' && store.mayRepeat(message.id)) {
      const answer = { question, reply: capChars(typed, PERSONAL_LIMITS.message), at };
      store.patchJob(job.id, { answers: [...job.answers, answer].slice(-ANSWERS_KEPT) });
    }
    this.over([message.id]);
  }

  /** The notifications of these messages go, on every device. */
  private over(ids: readonly string[]): void {
    this.core.attempt('notices', () => this.core.deps.notices.over(ids));
  }
}
