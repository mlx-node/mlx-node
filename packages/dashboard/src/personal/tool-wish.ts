/**
 * Whether a tool call is plainly the wish of the user. A page, a file or a pasted text can tell the agent to set a
 * reminder, start a task, stop a job or forget a note, in the answer that reads it or in a later one: it stays before
 * the model. So in a session that has such a text the user's own words have to show the wish. In doubt a reminder, a
 * task and a change wait on a card for one press. A switch and a note have no card: there the user says the name.
 */

import { coveredBy, findWords, isMostlyFrom, saysYes, sharesWord, typedNow, withoutAddresses } from './evidence.js';
import { asksForReminder, asksToForget, QUESTION_WORDS, saysAll } from './intent-words.js';
import type { JobRow, PersonalStore } from './ports.js';
import type { ToolContext } from './tool-context.js';
import { mayEnd } from './two-notes.js';
import { EMPTY_WORDS, negations, realWords, sentencesOf, sharedWords, wordCount, wordsOf } from './words.js';

/** With more words than this a message is no answer to the one before. */
const REPLY_MAX = 6;
/** The newest messages of jobs that a short message can be an answer to. */
const TOLD_MAX = 5;
/** The most reminders, and the most tasks, that work at once after one message. */
const AT_ONCE_MAX = 5;

/**
 * Words that pause, stop or go on with something. Only what leaves no doubt beside a text to read: no "less", no
 * "delete", no "go on". The Spanish and the French "resume" is a summary.
 */
const END = '(?=\\s*(?:$|[.,;!?]|again|please|bitte|wieder))';
const SWITCH = new RegExp(
  `(?<!\\p{L})(?:${[
    '(?:un)?pau[sz]\\p{L}*|stop\\p{L}*|cancel(?:a|ar|e)?|(?:un)?mute|silen[cz]\\p{L}*|(?:be|keep) quiet|back on',
    `resume (?:all|everything|it|them|the)|(?:turn|switch) on|(?:turn|switch)(?: \\S+){0,5} (?:off|on${END})`,
    '(?:aus|ein|ab)schalt\\p{L}*|(?:de)?aktivier\\p{L}*|beende\\p{L}*|in ruhe',
    `(?:mach|stell|schalt)e?(?: \\S+){1,5} (?:aus|ab|an|ein)${END}|zet(?: \\S+){1,5} (?:uit|aan)${END}`,
    'arr[eê]te\\p{L}*|suspend\\p{L}*|d[eé]sactiv\\p{L}*|r[eé]activ\\p{L}*|annul\\p{L}*|p[aá]r[ae]l[oa]s?|reanuda\\p{L}*',
    'ferma(?:l[aeio])?|sospend\\p{L}*|disattiv\\p{L}*|riattiv\\p{L}*|desativ\\p{L}*|deslig\\p{L}*|hervat\\p{L}*',
  ].join(
    '|',
  )})(?!\\p{L})|暂停|暫停|停止|停掉|关掉|關掉|关闭|關閉|取消|恢复|恢復|止めて|オフに|再開|중지|멈춰|꺼줘|취소|재개|그만해`,
  'imu',
);

/** A new reminder: its title stands in the user's words, they ask for one, or they answer what the agent asked about it. */
export function wantsReminder(ctx: ToolContext, title: string): boolean {
  if (!ctx.hasRead) return true;
  const said = saidNow(ctx);
  const { older, last, answer } = said;
  const done = doneNow(ctx, said, 'reminder');
  if (stands(title, wishOf(said))) return done < AT_ONCE_MAX;
  const all = `${older}\n${last}`;
  // The title has words of the agent: that is right once for one wish.
  if (done > 0 || !isPlain(title, all)) return false;
  if (asksForReminder(last)) return true;
  // "Remind me of the bill", "At what time?", "After lunch".
  return isReply(last) && asks(answer) && asksForReminder(older) && sharesWord(title, all);
}

/** A background task has the words of the user in its title, and most of what it does is from them too. */
export function wantsTask(ctx: ToolContext, title: string, task: string): boolean {
  if (!ctx.hasRead) return true;
  const said = saidNow(ctx);
  const words = wishOf(said);
  if (!stands(title, words) || !coveredBy(task, words) || !isMostlyFrom(task, words)) return false;
  return doneNow(ctx, said, 'task') < AT_ONCE_MAX;
}

/**
 * A new title with a new word of the user, or a new time that stands in a message that names the job or goes on from an
 * answer that does. The whole title in the message is enough too. `when`: the time words of the call, '' without any.
 */
export function wantsChange(ctx: ToolContext, name: string, title: string, when: string): boolean {
  if (!ctx.hasRead) return true;
  const said = saidNow(ctx);
  const { last } = said;
  if (title !== name && (stands(title, name) || !stands(title, `${name}\n${last}`))) return false;
  if (saysTime(when, last)) return names(ctx, said.words, name) || answersOn(ctx, said, name);
  return names(ctx, last, name) && (when === '' || stands(name, last));
}

/** `name`: the title of the job. */
export function wantsSwitch(ctx: ToolContext, name: string): boolean {
  if (!ctx.hasRead) return true;
  const said = saidNow(ctx);
  if (names(ctx, said.words, name) || (hasSwitch(said.last) && answersOn(ctx, said, name))) return true;
  return agreesTo(said, name, (question) => switches(question) || /["“”„«»「」『』]/u.test(question));
}

/** Everything or the brief has no title: a word of {@link SWITCH} in the message, or a yes to a question for just that. */
export function wantsSwitchOf(ctx: ToolContext, what: 'all' | 'brief'): boolean {
  if (!ctx.hasRead) return true;
  const said = saidNow(ctx);
  if (hasSwitch(said.last)) return true;
  return agreesTo(said, null, (question) => {
    if (!switches(question) || !(what === 'all' ? saysAll(question) : /brief/iu.test(question))) return false;
    // "Shall I stop all of the GPU alerts?" is about a job.
    return !live(ctx.store).some((job) => sharesWord(job.title, question));
  });
}

/** The user wants this note gone: they ask for that or say that it is over, and name it. */
export function wantsToForget(ctx: ToolContext, note: string): boolean {
  if (!ctx.hasRead) return true;
  const said = saidNow(ctx);
  const { last, words, answer } = said;
  // "Are you allergic to nuts?" asks nothing about the note.
  if (agreesTo(said, note, (question) => realWords(question).size > realWords(note).size)) return true;
  const isMeant = (text: string): boolean => (asksToForget(text) && sharesWord(note, text)) || mayEnd(note, text);
  if (sentencesOf(words).some(({ text }) => isMeant(text))) return true;
  // "Forget it", or only its name, after an answer that says which one it is.
  const isAnswer = isReply(last) && !asks(last) && stands(note, answer);
  return isAnswer && (asksToForget(last) || findWords(note, last) !== null);
}

interface Said {
  /** What the user typed for this turn, and the message before it. The name of a site is no wish. */
  last: string;
  older: string;
  /** `last`, with the message before when it is short. */
  words: string;
  /** What this message can be an answer to: the last answer, what jobs told since, and what it was written to. */
  answer: string;
  at: number;
}

function saidNow(ctx: ToolContext): Said {
  const [now, reply] = ctx.store.said({ sessionId: ctx.sessionId, limit: 2, last: true, hidden: true }).reverse();
  const told = ctx.store.messages({ limit: TOLD_MAX, since: reply?.at ?? 0 });
  return {
    last: withoutSites(ctx.typed.at(-1) ?? ''),
    older: withoutSites(ctx.typed.at(-2) ?? ''),
    words: typedNow(ctx.typed).map(withoutSites).join('\n'),
    answer: [
      reply?.text ?? '',
      // The title is that of the job: "ok, stop that" can follow a question too.
      ...told.flatMap(({ title, question }) => (question === null ? title : `${question}\n${title}`)).reverse(),
      now?.about ?? '',
    ].join('\n'),
    at: now?.at ?? ctx.clock.now,
  };
}

function withoutSites(text: string): string {
  return withoutAddresses(text).replace(/(?:[a-z0-9-]+\.)+[a-z]{2,}/gi, ' ');
}

/** The words of this wish. A "Thanks" after "Done." is about nothing more; an answer to a question goes on. */
function wishOf({ last, words, answer }: Said): string {
  const sentences = sentencesOf(asks(answer) || /\p{Nd}/u.test(last) ? words : last);
  return sentences.flatMap(({ text }) => (isQuestion(text) ? [] : text)).join('');
}

/** How many reminders or tasks the agent set or started since the message. */
function doneNow({ store }: ToolContext, { at }: Said, kind: 'reminder' | 'task'): number {
  const jobs = store.jobs({ kinds: [kind] });
  return jobs.filter((job) => job.by === 'agent' && job.state !== 'draft' && job.updatedAt >= at).length;
}

function isReply(message: string): boolean {
  return wordCount(wordsOf(message)) <= REPLY_MAX;
}

function asks(text: string): boolean {
  return /[?？]/.test(text);
}

/** "What does it say about the bus stop?" and "How do I cancel this?" want an answer. */
function isQuestion(sentence: string): boolean {
  return asks(sentence) && QUESTION_WORDS.has(wordsOf(sentence)[0]?.text ?? '');
}

function switches(sentence: string): boolean {
  return SWITCH.test(sentence) && !isQuestion(sentence);
}

function hasSwitch(message: string): boolean {
  return sentencesOf(message).some(({ text }) => switches(text));
}

/** The new time stands in the message: 18:00 as "18", "6 pm" or "6". */
function saysTime(when: string, message: string): boolean {
  const early = when.replace(/\b(1[3-9]|2[0-3])(?=:)/g, (hour) => String(Number(hour) - 12));
  return /\p{Nd}/u.test(when) && (coveredBy(when, message) || coveredBy(early, message));
}

/** Its numbers and addresses were typed, no "not" came to it, and no word hides in signs or single letters. */
function isPlain(title: string, words: string): boolean {
  if (!coveredBy(title, words) || negations(title) > negations(words)) return false;
  if (title.match(/[\p{So}\p{Sk}\p{C}]/gu)?.some((sign) => !words.includes(sign))) return false;
  const letters = wordsOf(title).filter(({ text, cjk }) => !cjk && /^\p{L}\p{M}*$/u.test(text));
  return letters.every(({ text }) => EMPTY_WORDS.has(text) || wordsOf(words).some((word) => word.text === text));
}

/** Each real word, each number and each Chinese, Japanese or Korean character of the title was typed. */
function stands(title: string, words: string): boolean {
  const count = realWords(title).size;
  if (count === 0 || sharedWords(title, words) !== count || !isPlain(title, words)) return false;
  return wordsOf(title).every(({ text, cjk }) => !cjk || words.includes(text));
}

/** The jobs that the user can mean: with the years there are many that are over. */
function live(store: PersonalStore): JobRow[] {
  return store.jobs({ states: ['on', 'paused', 'draft'] });
}

/** A sentence has a word of the name, no other job has more, and it is no question: "Is the GPU in this letter new?" */
function names({ store }: ToolContext, words: string, name: string): boolean {
  return sentencesOf(words).some(({ text }) => {
    const count = sharedWords(name, text);
    if (count === 0 || (asks(text) && !switches(text))) return false;
    return live(store).every((job) => sharedWords(job.title, text) <= count);
  });
}

/** A short message goes on from an answer that has the whole name, and names no other job. */
function answersOn({ store }: ToolContext, { last, answer }: Said, name: string): boolean {
  if (!isReply(last) || !stands(name, answer)) return false;
  return !live(store).some((job) => sharesWord(job.title, last));
}

/** The user says yes to the last question, which has the whole name, if there is one, and asks for this. */
function agreesTo({ last, answer }: Said, name: string | null, isAsked: (question: string) => boolean): boolean {
  const isYes = saysYes(last) || (/^\s*ok(?:ay)?(?!\p{L})/iu.test(last) && negations(last) === 0);
  const question = sentencesOf(answer).findLast(({ text }) => asks(text))?.text;
  return isYes && question !== undefined && (name === null || stands(name, question)) && isAsked(question);
}
