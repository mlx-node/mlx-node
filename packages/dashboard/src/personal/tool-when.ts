/**
 * Whether the user's message says the day and the time that a call gives a job. Days and times are compared, not their
 * words: "on Saturday" and "周六" stand for `sat` and for `2026-12-26`.
 */

import { readDay, readMoment, readRepeat, splitDay } from './day-words.js';
import { coveredBy, sharesWord } from './evidence.js';
import { FILLERS, REQUEST_WORDS } from './intent-words.js';
import type { JobRow } from './ports.js';
import { isTimeWord, refusedTimes, saidDays, saidTimes, saysRepeat } from './said-time.js';
import type { ToolContext } from './tool-context.js';
import { isSameBeat, repeats } from './tool-plan.js';
import { plain, sentencesOf, tellingWords, wordCount, wordsOf } from './words.js';
import { localOf } from './zone-time.js';

/** Words of moving a job, without accents. */
const MOVES = new Set(
  (
    'move moved make change shift push postpone reschedule bring set put switch ' +
    'verschieb verschiebe verschieben verleg verlege verlegen mach mache ander andere andern stell stelle setz setze leg ' +
    'deplace decale mets change repousse avance mueve cambia pon pasa aplaza sposta metti cambia rimanda muda mova passa adia ' +
    'verzet verplaats zet maak'
  ).split(' '),
);
/** They stand beside such a wish and say nothing of a page. */
const BESIDE = new Set(
  (
    'actually sorry oops hmm wait rather instead better thanks thank meant mean nope ups doch lieber besser sondern ' +
    'stattdessen danke nein meinte meine ' +
    'plutot finalement merci mejor gracias perdon meglio invece grazie scusa melhor desculpa obrigado obrigada liever nee bedankt'
  ).split(' '),
);
const MOVES_CJK = [
  '改',
  '换',
  '換',
  '挪',
  '移到',
  '推迟',
  '推遲',
  '提前',
  '变成',
  '変え',
  '変更',
  'ずらし',
  '바꿔',
  '옮겨',
  '미뤄',
];

/** "No, on Saturday." */
const BESIDE_CJK = ['不对', '不對', '不是', '还是', '還是', 'いや', 'やっぱ', '아니'];
/** A Chinese, Japanese or Korean answer of this length is only the day or the time. */
const ONLY_DAY = 2;

/**
 * The sentence is about nothing but another time for this job. "On Saturday" stands in much talk about a page: "read me
 * what the school wants on Saturday".
 */
export function onlyMoves(sentence: string, name: string): boolean {
  const words = wordsOf(sentence);
  const others = tellingWords(sentence).filter(({ text }) => !isTimeWord(text) && !sharesWord(text, name));
  const isMove = others.some(({ text }) => MOVES.has(plain(text))) || MOVES_CJK.some((part) => sentence.includes(part));
  const isBeside = ({ text }: { text: string }): boolean =>
    MOVES.has(plain(text)) || BESIDE.has(plain(text)) || FILLERS.has(text) || REQUEST_WORDS.has(text);
  if (!others.every(isBeside)) return false;
  if (isMove) return true;
  const isAnswer = BESIDE_CJK.some((part) => sentence.includes(part)) || wordCount(words) <= ONLY_DAY;
  const isQuestion = ['?', '？'].some((mark) => sentence.includes(mark));
  return !isQuestion && (isAnswer || !words.some((word) => word.cjk));
}

function hasDigit(text: string): boolean {
  return /\p{Nd}/u.test(text);
}

/** Its digits stand in the message: 18:00 as "18", "6 pm" or "6". */
function saysDigits(words: string, message: string): boolean {
  const early = words.replace(/\b(1[3-9]|2[0-3])(?=:)/g, (hour) => String(Number(hour) - 12));
  return hasDigit(words) && [words, early].some((form) => coveredBy(form, message, []));
}

/** What the time words of a call come to. `rest`: a repeat or minutes. */
interface Asked {
  day: string;
  date: string | null;
  time: string | null;
  rest: string;
}

function readAsked(when: string, clock: ToolContext['clock']): Asked {
  const words = when.split(' ').filter((word) => word !== '');
  // The repeat stands last, and "daily" is no day.
  for (let end = words.length; end > 0; end--) {
    const { day, time } = splitDay(words.slice(0, end).join(' ')) ?? { day: null, time: null };
    const date = day === null ? null : readDay(day, clock, time);
    if (date === null && (day !== null || time === null)) continue;
    return { day: day ?? '', date, time, rest: words.slice(end).join(' ') };
  }
  return { day: '', date: null, time: null, rest: words.join(' ') };
}

/** The dates of `mon,thu`; null for another repeat. */
function weekdaysOf(repeat: string, clock: ToolContext['clock']): string[] | null {
  const dates = repeat.split(',').map((day) => (hasDigit(day) ? null : readDay(day, clock)));
  return dates.every((date) => date !== null) ? dates : null;
}

/** The days and the times that a job has now. When it is over, a `time` alone means the next one. */
function hasNow({ nextAt, plan }: JobRow, time: string | null, clock: ToolContext['clock']): Array<string | null> {
  const moment = readMoment({ time }, clock);
  const next = nextAt === null ? [moment.ok ? moment.date : null] : Object.values(localOf(nextAt, clock.zone));
  const days = plan.type === 'week' ? plan.days.map((day) => readDay(day, clock)) : [];
  return [...next, ...days, 'time' in plan ? plan.time : null];
}

/** The repeat of the call is the one that the job has already. */
function hasBeat(job: JobRow, repeat: string, date: string | null, clock: ToolContext['clock']): boolean {
  const first = { date: date ?? localOf(clock.now, clock.zone).date, time: '00:00' };
  const read = readRepeat(repeat, first, clock);
  return read.ok && isSameBeat(read.plan, job.plan);
}

/**
 * The message says a day or a time that the call names. A word such as "tomorrow" or "noon" is enough only in a sentence
 * that {@link onlyMoves}. What the call names beside it stands in the message too, or is as the job has it already.
 */
export function saysWhen({ clock, store }: ToolContext, name: string, when: string, message: string): boolean {
  const { day, date, time, rest } = readAsked(when, clock);
  if (time !== null && refusedTimes(message).has(time)) return false;
  const plainly = sentencesOf(message)
    .filter(({ text }) => onlyMoves(text, name))
    .map(({ text }) => text)
    .join('\n');
  const saidIn = (text: string): string[] => [...saidDays(text, clock), ...saidTimes(text)];
  const said = new Set(saidIn(plainly));
  const jobs = store.jobs().filter((job) => job.title === name);
  const known = new Set([...jobs.flatMap((job) => hasNow(job, time, clock)), ...saidIn(message)]);
  const weekdays = weekdaysOf(rest, clock);
  const parts: Array<{ value: string; isSaid: boolean }> = (weekdays ?? []).map((value) => ({
    value,
    isSaid: said.has(value),
  }));
  if (date !== null) parts.push({ value: date, isSaid: said.has(date) || saysDigits(day, message) });
  if (time !== null) parts.push({ value: time, isSaid: said.has(time) || saysDigits(time, message) });
  // "Once" for a job that repeats takes its other times away.
  const isEnd = rest !== '' && !repeats({ repeat: rest });
  if (isEnd && jobs.some(({ plan }) => plan.type !== 'once')) return false;
  const isNewBeat =
    repeats({ repeat: rest === '' ? undefined : rest }) && !jobs.some((job) => hasBeat(job, rest, date, clock));
  if (isNewBeat && weekdays !== null) {
    // "Noon is better" for a job of Monday and Thursday does not make it one of Monday alone.
    if (!weekdays.some((day) => said.has(day))) return false;
  } else if (isNewBeat && hasDigit(rest)) {
    parts.push({ value: rest, isSaid: saysDigits(rest, message) || coveredBy(rest, plainly) });
  } else if (isNewBeat && !saysRepeat(message)) return false;
  return parts.some(({ isSaid }) => isSaid) && parts.every(({ value, isSaid }) => isSaid || known.has(value));
}
