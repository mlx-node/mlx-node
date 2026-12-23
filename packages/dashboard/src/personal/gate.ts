/**
 * What may interrupt the user. Code decides, line by line, and the first line that fits counts: a message, a line of
 * the next brief, or the Activity page alone. Its input is a checked result, so no text here holds an address.
 */

import { sameWords, type RunOutput } from './output.js';
import type { JobDelivery, JobKind, MessageKind, PersonalSettings } from './types.js';
import { addDays, isClock, localOf, momentAt } from './zone-time.js';

/** This many failures in a row pause a job. */
export const FAILS_MAX = 3;

export interface GateInput {
  kind: JobKind;
  /** The user pressed Run now. */
  byHand: boolean;
  delivery: JobDelivery;
  /** Empty: tell each time. */
  tellWhen: string;
  stopWhen: string;
  atNight: boolean;
  /** Failures in a row before this run. */
  fails: number;
  outcome: { ok: true; output: RunOutput } | { ok: false; why: string };
  /** What this job told last. */
  last: { text: string; report: string | null; question: string | null } | null;
  briefOn: boolean;
  /** The end of the quiet hours that `now` is in. */
  quietUntil: number | null;
  /** Notifications today that count against `perDay`. */
  notified: number;
  /** 0: no limit. */
  perDay: number;
  now: number;
}

interface Decision {
  /** One sentence for the Activity page. */
  why: string;
  /** Failures in a row after this run; the third one pauses the job. */
  fails: number;
  pauses: boolean;
  /** The job's end condition is true. */
  ends: boolean;
}

export type Verdict = Decision &
  (
    | {
        to: 'message';
        kind: MessageKind;
        text: string;
        /** The run itself did not work. */
        failed: boolean;
        /** Null: no notification. */
        notifyAt: number | null;
        counts: boolean;
        /** What the next brief says of it, beside the message. */
        briefLine: string | null;
      }
    | { to: 'brief'; text: string }
    | { to: 'log'; failed: boolean }
  );

export const ENDED = 'This is what you waited for, so it stops now.';
/** In front, because a line of the brief can be cut. */
const ENDED_LINE = 'It has ended.';

export function judge(input: GateInput): Verdict {
  const { outcome, now } = input;
  const told = outcome.ok && outcome.output.result !== 'failed' ? outcome.output : null;
  const isAsked = input.kind === 'reminder' || input.kind === 'task' || input.byHand;
  // 1. What the user asked for by hand always comes, and it neither fails a job nor uses up a limit.
  if (isAsked) return told === null ? askedAndFailed(input) : asked(input, told);
  // 2. A failure is for the Activity page, the third in a row for the user.
  if (told === null) return failed(input);
  const ends = told.stop && input.stopWhen.trim() !== '';
  const decision = { why: whyOf(told), fails: 0, pauses: false, ends };
  const text = ends ? endedText(told) : messageText(told);
  const quiet = {
    ...decision,
    to: 'message',
    kind: input.kind,
    text,
    failed: false,
    notifyAt: null,
    counts: false,
    briefLine: null,
  } as const;
  // 3. Nothing new. A job never ends without a word.
  if (!ends && told.result === 'silent') return { ...decision, to: 'log', failed: false };
  if (!ends && isRepeat(input, told)) {
    return { ...decision, to: 'log', failed: false, why: 'It told you the same last time.' };
  }
  // 4. Where the user wants it.
  if (input.delivery === 'log') {
    return ends ? quiet : { ...decision, to: 'log', failed: false, why: `Only for this page. ${decision.why}`.trim() };
  }
  if (input.delivery === 'brief') {
    if (!input.briefOn) return quiet;
    // An answer needs a message, and the brief takes an open question by itself. An end is told in full.
    if (told.question !== null) return quiet;
    if (ends) return { ...quiet, briefLine: `${ENDED_LINE} ${messageText(told)}` };
    return { ...decision, to: 'brief', text };
  }
  // 5. A message, and its notification when it may come.
  if (input.perDay > 0 && input.notified >= input.perDay) {
    return {
      ...quiet,
      why: `It came without a notification: the limit of the day was reached. ${decision.why}`.trim(),
    };
  }
  return { ...quiet, notifyAt: input.atNight ? now : (input.quietUntil ?? now), counts: true };
}

function asked(input: GateInput, told: RunOutput): Verdict {
  const ends = told.stop && input.stopWhen.trim() !== '';
  return {
    to: 'message',
    kind: input.kind,
    text: ends ? endedText(told) : messageText(told),
    failed: false,
    notifyAt: input.now,
    counts: false,
    briefLine: null,
    why: whyOf(told),
    fails: 0,
    pauses: false,
    ends,
  };
}

function askedAndFailed(input: GateInput): Verdict {
  const why = failWhy(input.outcome);
  return {
    to: 'message',
    kind: input.kind,
    text: `This did not work. ${why}`,
    failed: true,
    notifyAt: input.now,
    counts: false,
    briefLine: null,
    why,
    fails: input.fails,
    pauses: false,
    ends: false,
  };
}

function failed(input: GateInput): Verdict {
  const why = failWhy(input.outcome);
  const fails = input.fails + 1;
  if (fails < FAILS_MAX) return { to: 'log', failed: true, why, fails, pauses: false, ends: false };
  return {
    to: 'message',
    kind: 'problem',
    text: `It did not work ${FAILS_MAX} times in a row, so it is paused. The last time: ${why}`,
    failed: true,
    notifyAt: input.quietUntil ?? input.now,
    counts: false,
    briefLine: null,
    why,
    fails,
    pauses: true,
    ends: false,
  };
}

function failWhy(outcome: GateInput['outcome']): string {
  if (!outcome.ok) return outcome.why;
  return sentence(outcome.output.reason || outcome.output.message) || 'A source did not work.';
}

function whyOf(told: RunOutput): string {
  return (
    sentence(told.reason) || (told.result === 'silent' ? 'There was nothing to tell.' : 'It had something to tell.')
  );
}

function endedText(told: RunOutput): string {
  return [messageText(told), ENDED].filter((part) => part !== '').join('\n\n');
}

function messageText(told: RunOutput): string {
  if (told.message === '' && told.question !== null) return '';
  return (
    told.message || (told.reason === '' ? 'There is nothing new.' : `There is nothing new. ${sentence(told.reason)}`)
  );
}

export function sentence(text: string): string {
  const line = text.trim();
  return line === '' || /[.!?…。！？]$/.test(line) ? line : `${line}.`;
}

/** The job has no condition of its own: each run tells. */
export function tellsAlways(tellWhen: string): boolean {
  const words = tellWhen.trim().toLowerCase();
  return words === '' || words === 'always';
}

/** "Tell each time" is never silenced: the user asked for every one. */
function isRepeat(input: GateInput, told: RunOutput): boolean {
  if (input.last === null || tellsAlways(input.tellWhen)) return false;
  return (
    sameWords(input.last.text, told.message) &&
    sameWords(input.last.question ?? '', told.question ?? '') &&
    sameWords(input.last.report ?? '', told.report ?? '')
  );
}

// ---- Quiet hours -------------------------------------------------------------------------------------------------

/** The end of the quiet hours that `at` is in; null outside of them and when they are off. */
export function quietEnd(at: number, quiet: PersonalSettings['quiet'], zone: string): number | null {
  const { from, to } = quiet;
  if (!quiet.on || !isClock(from) || !isClock(to) || from === to) return null;
  const { date, time } = localOf(at, zone);
  const isOverNight = from > to;
  const isIn = isOverNight ? time >= from || time < to : time >= from && time < to;
  if (!isIn) return null;
  const end = momentAt(isOverNight && time >= from ? addDays(date, 1) : date, to, zone);
  // In the hour that comes twice the end can be behind.
  return end > at ? end : null;
}
