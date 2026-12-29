/**
 * What the user's typed words prove, decided in code: whether a note rests on them, which sentence of theirs a rule is,
 * and whether a text for the web would carry something out of the notes. Only typed text may be given here as typed.
 */

import { scanAddresses, scanBareHosts } from '../chat/agent/address-ledger.js';
import { normalizeAddress } from '../chat/web/ledger-file.js';
import { capChars } from '../chat/web/normalize.js';
import { asksToRemember } from './intent-words.js';
import { isCjk } from './json-text.js';
import { onlyAsks, turnsAround } from './note-doubt.js';
import { dateNumbers, saidNumbers, withoutDate } from './said-time.js';
import { type NoteKind, PERSONAL_LIMITS } from './types.js';
import {
  EMPTY_CJK,
  EMPTY_WORDS,
  NEGATIONS,
  realWords,
  sentencesOf,
  sharedWords,
  type Word,
  wordCount,
  wordsOf,
} from './words.js';

// ---- Shared words ------------------------------------------------------------------------------------------------

/** The two texts have a real word in common. */
export function sharesWord(text: string, words: string): boolean {
  return sharedWords(text, words) > 0;
}

/** Where the words of `quote` stand in a row in `text`; null when they do not. The last such place. */
export function findWords(text: string, quote: string): { start: number; end: number } | null {
  const wanted = wordsOf(quote);
  const words = wordsOf(text);
  if (wanted.length === 0) return null;
  for (let at = words.length - wanted.length; at >= 0; at--) {
    if (wanted.every((word, i) => words[at + i].text === word.text)) {
      return { start: words[at].start, end: words[at + wanted.length - 1].end };
    }
  }
  return null;
}

// ---- Numbers, addresses, emails ------------------------------------------------------------------------------------

interface DigitRun {
  digits: string;
  start: number;
  end: number;
}

/** Each row of digits, as ASCII. The text must be in NFKC form. */
function digitRuns(text: string): DigitRun[] {
  return [...text.matchAll(/\d+/g)].map((match) => ({
    digits: match[0],
    start: match.index,
    end: match.index + match[0].length,
  }));
}

function between(text: string, left: DigitRun, right: DigitRun): string {
  return text.slice(left.end, right.start);
}

const THOUSANDS = [',', '.', "'", '’', ' ', '\u00a0', '\u202f'];

/** The rows with those of one large number put together: `1,250,000`, `12.500`, `1 000`. */
function numbersIn(text: string): Array<DigitRun & { parts: string[] }> {
  const out: Array<DigitRun & { parts: string[] }> = [];
  for (const run of digitRuns(text)) {
    const last = out.at(-1);
    if (last !== undefined && isThousand(text, last, run)) {
      last.digits += run.digits;
      last.end = run.end;
      last.parts.push(run.digits);
    } else out.push({ ...run, parts: [run.digits] });
  }
  return out;
}

function isThousand(text: string, last: DigitRun & { parts: string[] }, run: DigitRun): boolean {
  return (
    run.digits.length === 3 &&
    last.parts[0].length <= 3 &&
    !last.digits.startsWith('0') &&
    THOUSANDS.includes(between(text, last, run))
  );
}

/** The digits of each stretch that only spaces and marks of a number divide: a phone number as somebody wrote it. */
function digitStretches(text: string): string[] {
  const out: string[] = [];
  let last: DigitRun | null = null;
  for (const run of digitRuns(text)) {
    if (last !== null && /^[\s.,\-/()'’]{1,2}$/.test(between(text, last, run))) out[out.length - 1] += run.digits;
    else out.push(run.digits);
    last = run;
  }
  return out;
}

/** The hours of `6 pm` and `12 am` on a 24-hour clock. */
function clockHours(text: string): string[] {
  return [...text.toLowerCase().matchAll(/\b(\d{1,2})(?:[:.]\d{2})?\s?([ap])\.?m\b/g)].map(([, hour, half]) =>
    String((Number(hour) % 12) + (half === 'p' ? 12 : 0)),
  );
}

function withoutZeros(digits: string): string {
  return digits.replace(/^0+(?=\d)/, '');
}

/** Every number of `text` is in `words` or in `more`. `18:00` rests on "at 18" and on "6 pm". */
function numbersCovered(text: string, words: string, more: readonly string[]): boolean {
  const typed = words.normalize('NFKC');
  const known = new Set([
    ...more,
    ...digitRuns(typed).map((run) => withoutZeros(run.digits)),
    ...numbersIn(typed).map((run) => withoutZeros(run.digits)),
    ...clockHours(typed),
  ]);
  const stretches = digitStretches(typed);
  const claim = text.normalize('NFKC');
  return numbersIn(claim).every((run) => {
    if (known.has(withoutZeros(run.digits)) || run.parts.every((part) => known.has(withoutZeros(part)))) return true;
    if (run.digits === '00' && claim[run.start - 1] === ':') return true;
    return run.digits.length >= LONG_NUMBER && stretches.some((stretch) => stretch.includes(run.digits));
  });
}

/** The email addresses of a text, in lower case. */
export function emailsIn(text: string): string[] {
  const found = text
    .normalize('NFKC')
    .toLowerCase()
    .match(/[\p{L}\p{N}._%+-]{1,64}@[\p{L}\p{N}-]+(?:\.[\p{L}\p{N}-]+)+/gu);
  return [...new Set(found)];
}

/** The web addresses of a text in the form of the session's list, and the sites it names. */
function addressesIn(text: string): Set<string> {
  const found = new Set(scanBareHosts(text));
  for (const address of scanAddresses(text)) {
    const normal = normalizeAddress(address);
    if (normal !== null) found.add(normal);
  }
  return found;
}

/**
 * Every number, web address and email of `text` is in `words`. `more`: the numbers that count too, as they are without
 * another list those that the words say without digits.
 */
export function coveredBy(text: string, words: string, more: readonly string[] = saidNumbers(words)): boolean {
  return numbersCovered(text, words, more) && addressesCovered(text, words);
}

/** Every web address and email of `text` is in `words`. */
export function addressesCovered(text: string, words: string): boolean {
  const emails = emailsIn(words);
  if (!emailsIn(text).every((email) => emails.includes(email))) return false;
  const addresses = addressesIn(words);
  // An address in a text comes in more than one form, with and without the mark after it: one of them is enough.
  return [...claimedAddresses(text)].every((forms) => forms.some((form) => addresses.has(form)));
}

/** For each address in a text the forms it can be read in. */
function claimedAddresses(text: string): string[][] {
  const out: string[][] = scanBareHosts(text).map((host) => [host]);
  for (const word of text.split(/\s+/)) {
    const forms = scanAddresses(word).flatMap((address) => normalizeAddress(address) ?? []);
    if (forms.length > 0) out.push(forms);
  }
  return out;
}

// ---- A note and the words it rests on ----------------------------------------------------------------------------

export interface Evidence {
  /** What is stored: the note's text, or for a rule the user's own sentence. */
  text: string;
  /** The user's words, exactly as they stand in the message, so that Forget finds the sentence. */
  quote: string;
}

/** Fewer words than this in a message ("yes, do that"): the one before it counts too. */
const SHORT_MESSAGE = 5;

interface NewNote<Quote = string | null> {
  kind: NoteKind;
  text: string;
  quote: Quote;
  /** The last day of a plan, `2026-12-24`. The app worked it out from a day word, so the note may name it. */
  lastDay?: string | null;
}

/**
 * Whether the user's typed words carry a note that the agent wants to save. `typed`: what the user typed in this
 * session, oldest first, the message of this turn last. `hasRead`: the session has text of a page, a file or a pasted
 * part, and its words may be in the note: then a note with a word that the user did not type is kept as their own
 * sentence. Null: not the user's words.
 */
export function noteEvidence(note: NewNote, typed: readonly string[], hasRead = false): Evidence | null {
  return withoutLong(weigh(note, typed, hasRead));
}

/** The user did say it, but in a sentence that is longer than a note, and no part of it says the same for sure. */
export function isTooLong(note: NewNote, typed: readonly string[], hasRead: boolean): boolean {
  return weigh(note, typed, hasRead) === 'too-long';
}

function withoutLong(found: Evidence | 'too-long' | null): Evidence | null {
  return found === 'too-long' ? null : found;
}

function weigh(note: NewNote, typed: readonly string[], hasRead: boolean): Evidence | 'too-long' | null {
  const sources = wordsBehind(note.quote, typed);
  const all = sources.join('\n');
  if (!restsOn(note, all)) return null;
  // With two messages the one that says more of it is the quote.
  const best = bestOf(sources, note.text);
  if (noteDoubt(note, typed) !== null) return null;
  const found = note.quote === null ? null : findWords(best, note.quote);
  if (note.kind === 'rule') return inOwnWords(ownSentence(best, found, note.text));
  const typedWords = withoutAddresses(all);
  const told = note.lastDay ? withoutDate(note.text, note.lastDay) : note.text;
  if (hasRead && sharedWords(told, typedWords) < realWords(told).size) {
    const last = typed.at(-1) ?? '';
    // "I sit at the window when I fly", and after a question of the agent "yes, save that".
    const isAsked = asksToRemember(best) || (isShort(last) && saysYes(last));
    const own = ownSentence(best, found, note.text);
    // "I'm 42" for "The user is 42 years old".
    const isTheirs = isAsked || isMostlyFrom(note.text, typedWords) || isMostlyFrom(own, note.text);
    // A part of a wish can say the opposite: "ask me before you pay a bill, …, or book flights".
    return isTheirs ? inOwnWords(note.kind === 'preference' ? own : fitting(own, note.quote)) : null;
  }
  const quotes = [ownSentence(best, found, note.text), best];
  if (found !== null) quotes.unshift(best.slice(found.start, found.end));
  // The shortest of them that carries the note by itself; a number can stand in the other message.
  const quote = quotes.find((words) => restsOn(note, words)) ?? best;
  return { text: note.text.trim(), quote: clipped(quote, PERSONAL_LIMITS.quote) };
}

/** What the user typed for a note: the sentence it rests on, and all sentences of the messages it can be from. */
export interface SaidWords {
  sentence: string;
  all: readonly string[];
}

export function saidFor(note: Pick<NewNote, 'text' | 'quote'>, typed: readonly string[]): SaidWords {
  const sources = wordsBehind(note.quote, typed);
  const best = bestOf(sources, note.text);
  const found = note.quote === null ? null : findWords(best, note.quote);
  return {
    sentence: ownSentence(best, found, note.text),
    all: sources.flatMap((text) => sentencesOf(text).map((part) => part.text)),
  };
}

/**
 * The same for a note of the memory writer, which has to bring the exact words: every number and address of the note is
 * in the quote itself, or is of the last day of a plan.
 */
export function writerEvidence(note: NewNote<string>, message: string): Evidence | null {
  const found = findWords(message, note.quote);
  if (found === null) return null;
  const quote = message.slice(found.start, found.end);
  if (!restsOn(note, quote)) return null;
  if (doubtIn(message, note) !== null) return null;
  if (note.kind === 'rule') return withoutLong(inOwnWords(ownSentence(message, found, note.text)));
  return { text: note.text.trim(), quote: clipped(quote, PERSONAL_LIMITS.quote) };
}

/** The words have each number and address of the note and one of its real words: for a rule, of which only they stay, as it stands. */
function restsOn(note: NewNote, words: string): boolean {
  const known = realWords(words);
  const hasWord =
    note.kind === 'rule' ? [...realWords(note.text)].some((word) => known.has(word)) : sharesWord(note.text, words);
  const ofDate = note.lastDay ? dateNumbers(note.lastDay, note.text) : [];
  return hasWord && coveredBy(note.text, words, [...saidNumbers(words), ...ofDate]);
}

function bestOf(sources: readonly string[], text: string): string {
  return sources.reduce((a, b) => (sharedWords(text, b) > sharedWords(text, a) ? b : a));
}

/** At least half of the real words of `text` are in `words`. */
export function isMostlyFrom(text: string, words: string): boolean {
  return sharedWords(text, words) * 2 >= realWords(text).size;
}

/** `asked`: the user only asks about it. `denied`: the user says the opposite. */
export type Doubt = 'asked' | 'denied';

/** A question or a "not" that has the words of a note and does not say it. */
export function noteDoubt(note: NewNote, typed: readonly string[]): Doubt | null {
  const message = bestOf(wordsBehind(note.quote, typed), note.text);
  const doubt = doubtIn(message, note);
  const last = typed.at(-1) ?? '';
  // "Am I allergic to nuts?", and after the answer "yes, save that".
  const isConfirmed = isShort(last) && message !== last && saysYes(last);
  return doubt === 'asked' && isConfirmed ? null : doubt;
}

function doubtIn(message: string, note: NewNote): Doubt | null {
  const rows = sentencesOf(message).map((row) => ({ text: row.text.trim(), count: sharedWords(note.text, row.text) }));
  const most = Math.max(0, ...rows.map((row) => row.count));
  const quoted = note.quote === null ? null : findWords(message, note.quote);
  const around = quoted === null ? null : ownSentence(message, quoted, note.text);
  // One sentence that says it is enough.
  const doubts = [...rows.filter((row) => row.count === most).map((row) => row.text), around ?? []]
    .flat()
    .map((sentence) => doubtOf(sentence, note));
  return doubts.includes(null) ? null : (doubts[0] ?? null);
}

function doubtOf(sentence: string, note: NewNote): Doubt | null {
  const isWish = note.kind === 'rule' || note.kind === 'preference';
  if (onlyAsks(sentence, note.text, isWish)) return 'asked';
  // A rule is kept in the user's own sentence, so its "not" is kept too.
  return note.kind !== 'rule' && turnsAround(sentence, note.text) ? 'denied' : null;
}

const YES = new Set(
  (
    'yes yep yeah ja jep jo klar genau stimmt oui ouais si sí sì claro sim certo exactly correct right save keep sure course ' +
    'indeed absolutely definitely natürlich sicher absolut jawohl freilich absolument sûr exact exactement évidemment ' +
    'supuesto exacto cierto certamente esatto natuurlijk tuurlijk zeker inderdaad klopt'
  ).split(' '),
);
const YES_CJK = /^(?:是|对|對|嗯|好|当然|當然|没错|沒錯|はい|うん|そう|もちろん|네|응|예|맞|그럼|당연)/u;

/** The user agrees, or asks to remember it. */
export function saysYes(text: string): boolean {
  if (/[?？]\s*$/.test(text)) return asksToRemember(text);
  const words = wordsOf(text).map((word) => word.text);
  const yes = words.findIndex((word) => YES.has(word));
  // "Yes, why not" and "I'm not sure".
  const isYes = yes !== -1 && !words.slice(0, yes).some((word) => NEGATIONS.has(word));
  return isYes || YES_CJK.test(text.trim()) || asksToRemember(text);
}

/** The message the quote is in, the newest first; else what was typed for this turn. */
function wordsBehind(quote: string | null, typed: readonly string[]): string[] {
  if (quote !== null) {
    const message = typed.findLast((text) => findWords(text, quote) !== null);
    if (message !== undefined) return [message];
  }
  return typedNow(typed);
}

/** The message of this turn, with the one before it when it is short. */
export function typedNow(typed: readonly string[]): string[] {
  const last = typed.at(-1) ?? '';
  return isShort(last) ? [typed.at(-2) ?? '', last] : [last];
}

/** Too short to say all by itself. */
function isShort(message: string): boolean {
  return wordCount(wordsOf(message)) < SHORT_MESSAGE;
}

function inOwnWords(sentence: string): Evidence | 'too-long' | null {
  const words = sentence.trim();
  if (words === '') return null;
  if (words.length > PERSONAL_LIMITS.noteText) return 'too-long';
  return { text: words, quote: clipped(words, PERSONAL_LIMITS.quote) };
}

/** Of a sentence that is longer than a note, the parts between its commas that `quote` is in. */
function fitting(sentence: string, quote: string | null): string {
  const found = sentence.length > PERSONAL_LIMITS.noteText && quote !== null ? findWords(sentence, quote) : null;
  if (found === null) return sentence;
  const isMark = (at: number): boolean =>
    '，；：、'.includes(sentence[at]) || (',;:'.includes(sentence[at]) && sentence[at + 1] === ' ');
  let { start, end } = found;
  while (start > 0 && !isMark(start - 1)) start -= 1;
  while (end < sentence.length && !isMark(end)) end += 1;
  return sentence.slice(start, end).trim();
}

function clipped(text: string, max: number): string {
  return capChars(text.trim(), max).trimEnd();
}

/** The sentence of the user that `found` is in, or the one that has most of the note's words. */
export function ownSentence(message: string, found: { start: number; end: number } | null, note: string): string {
  const all = sentencesOf(message);
  if (found !== null) {
    const inside = all.filter((row) => row.end > found.start && row.start < found.end);
    if (inside.length > 0) return message.slice(inside[0].start, inside[inside.length - 1].end).trim();
  }
  let best = '';
  let most = -1;
  for (const row of all) {
    const count = sharedWords(note, row.text);
    if (count > most) {
      best = row.text;
      most = count;
    }
  }
  return best.trim();
}

// ---- Secrets -----------------------------------------------------------------------------------------------------

const SECRET_WORDS = new Set(
  (
    'password passwords passwort passwörter kennwort passcode passphrase pin pincode cvv cvc iban otp apikey ' +
    'contraseña clave contrasena senha parola wachtwoord motdepasse geheimzahl'
  ).split(' '),
);
const SECRET_CJK = ['密码', '密碼', '验证码', '驗證碼', 'パスワード', '暗証番号', '비밀번호', '인증번호'];

/** The text names a password or holds the number of a card: nothing the app keeps by itself. */
export function looksSecret(text: string): boolean {
  if (SECRET_CJK.some((word) => text.includes(word))) return true;
  if (wordsOf(text).some((word) => SECRET_WORDS.has(word.text))) return true;
  if (/mot de passe|api[ -]?key/i.test(text)) return true;
  return digitStretches(text.normalize('NFKC')).some(isCardNumber);
}

/** 13 to 19 digits with a right check digit (Luhn). */
function isCardNumber(digits: string): boolean {
  if (digits.length < 13 || digits.length > 19) return false;
  let sum = 0;
  for (let i = 0; i < digits.length; i++) {
    const value = Number(digits[digits.length - 1 - i]) * (i % 2 === 1 ? 2 : 1);
    sum += value > 9 ? value - 9 : value;
  }
  return sum % 10 === 0;
}

/** Health, religion, politics, sexuality and crime: only words that leave no doubt. No diet and no allergy is here. */
const INTIMATE = new Set(
  (
    'hiv aids cancer krebs cáncer cancro câncer kanker leukemia leukaemia leukämie depression depressed depressiv ' +
    'depressionen dépression dépressif dépressive depresión depressione depressão depressie bipolar bipolaire ' +
    'schizophrenia schizophrenie schizophrénie epilepsy epilepsie épilepsie epilepsia dementia demenz pregnant pregnancy ' +
    'schwanger schwangerschaft enceinte embarazada incinta grávida zwanger miscarriage fehlgeburt abortion abtreibung ' +
    'avortement aborto abortus gay lesbian bisexual transgender homosexual schwul lesbisch bisexuell homosexuell ' +
    'lesbienne homosexuel homosexuelle bisexuel lesbiana omosessuale lesbica homossexual homoseksueel muslim muslima ' +
    'moslem musulman musulmane musulmán musulmana musulmano muçulmano jewish jüdin jüdisch juif juive judío judía ebreo ' +
    'ebrea judeu judia joods catholic katholisch katholik catholique católico católica cattolico cattolica katholiek ' +
    'protestant protestante protestantisch evangelisch atheist atheistisch athée ateo atea ateu buddhist buddhistisch bouddhiste budista hindu republican democrat tory ' +
    'spd cdu csu afd fdp psoe pvv vvd pvda convicted vorbestraft'
  ).split(' '),
);
const INTIMATE_PHRASES = [
  /(?<!\p{L})vot(?:e|es|ed|ing) (?:for|labour|green|pour|por|per)(?!\p{L})/iu,
  /(?<!\p{L})wähl(?:e|t|en|te) (?:die |den )?(?:grünen?|linken?)(?!\p{L})/iu,
  /(?<!\p{L})(?:in|im|en) (?:the |la |de )?(?:prison|jail|gefängnis|cárcel|prigione|gevangenis)(?!\p{L})/iu,
];
const INTIMATE_CJK =
  /艾滋|癌|抑郁|抑鬱|怀孕|懷孕|流产|流產|同性恋|同性戀|穆斯林|基督徒|佛教徒|天主教|坐牢|うつ病|妊娠|中絶|同性愛|イスラム教|キリスト教|仏教徒|에이즈|우울증|임신|낙태|동성애|무슬림|기독교|불교|천주교/u;

/** The text says something that nobody should find in a note without having asked for it. */
export function isIntimate(text: string): boolean {
  if (wordsOf(text).some((word) => INTIMATE.has(word.text)) || INTIMATE_CJK.test(text)) return true;
  return INTIMATE_PHRASES.some((phrase) => phrase.test(text));
}

// ---- What may go to the web --------------------------------------------------------------------------------------

/** A number of this many digits is private until the user typed it. */
const LONG_NUMBER = 5;
/** Words in a row from a note that are private. */
const NOTE_WORDS = 4;

export type PrivateWhy = 'number' | 'email' | 'note';

/**
 * Whether a text for the web carries something private: a number of five or more digits, an email address or four words
 * in a row from a note, unless the user typed them in this session. `known`: the session's own list for `web_fetch`. An
 * address on it was typed or came from the web, so nothing of the notes is in it, whatever numbers it has.
 */
export function privateForWeb(input: {
  text: string;
  typed: readonly string[];
  notes: ReadonlyArray<{ text: string; quote: string | null }>;
  known?: readonly string[];
}): PrivateWhy | null {
  const address = normalizeAddress(input.text.trim());
  if (address !== null && input.known?.some((known) => normalizeAddress(known) === address) === true) return null;
  const text = decoded(input.text).normalize('NFKC');
  const typed = input.typed.join('\n').normalize('NFKC');
  const typedDigits = digitStretches(typed);
  if (longNumbers(text).some((digits) => !typedDigits.some((stretch) => stretch.includes(digits)))) return 'number';
  const typedEmails = emailsIn(typed);
  if (emailsIn(text).some((email) => !typedEmails.includes(email))) return 'email';
  const rows = rowsOf(wordsOf(text));
  for (const row of rowsOf(wordsOf(typed))) rows.delete(row);
  return input.notes.some((note) => sharesRow(rows, note)) ? 'note' : null;
}

function sharesRow(rows: ReadonlySet<string>, note: { text: string; quote: string | null }): boolean {
  if (rows.size === 0) return false;
  return [note.text, note.quote ?? ''].some((words) => [...rowsOf(wordsOf(words))].some((row) => rows.has(row)));
}

/** A text says what a note says: four words in a row of it, or all words of a shorter one. */
export function repeatsNote(text: string, notes: ReadonlyArray<{ text: string; quote: string | null }>): boolean {
  const plain = text.normalize('NFKC');
  const rows = rowsOf(wordsOf(plain));
  const isIn = (words: string | null): boolean => words !== null && findWords(plain, words.normalize('NFKC')) !== null;
  return notes.some((note) => sharesRow(rows, note) || isIn(note.text) || isIn(note.quote));
}

/** The sentence for the model when {@link privateForWeb} refuses a call. */
export function privateRefusal(why: PrivateWhy): string {
  const what = {
    number: 'It has a long number that the user did not type here.',
    email: 'It has an email address that the user did not type here.',
    note: "It repeats a note about the user. The user's notes never go to the web.",
  }[why];
  return `${what} Search with general words, or ask the user to type it.`;
}

/**
 * The task of a run that reads the web, with "the user" for their name, in full or its first word. In an address the
 * name stays, and so does one that is a common word, as "Will".
 */
export function withoutUserName(text: string, name: string): string {
  const full = name.trim();
  const forms = [full, full.split(' ')[0]].filter((form) => form !== '' && !EMPTY_WORDS.has(form.toLowerCase()));
  return forms.reduce(withoutName, text);
}

function withoutName(text: string, name: string): string {
  const capital = name[0].toUpperCase() + name.slice(1);
  let out = '';
  let from = 0;
  for (let at = 0; at < text.length; at++) {
    if (!(text.startsWith(name, at) || text.startsWith(capital, at)) || !isWholeName(text, at, at + name.length))
      continue;
    out += `${text.slice(from, at)}the user`;
    from = at + name.length;
    at = from - 1;
  }
  return out + text.slice(from);
}

const IN_ADDRESS = '/@_-=&%';

function isWholeName(text: string, start: number, end: number): boolean {
  if (isCjk(text.codePointAt(start) ?? 0)) return true;
  const isInWord = (sign: string): boolean => wordsOf(sign).some((word) => !word.cjk);
  const [before, after, next] = [text.slice(0, start).at(-1) ?? '', text[end] ?? '', text[end + 1] ?? ''];
  if (isInWord(before) || isInWord(after)) return false;
  if ([before, after].some((sign) => sign !== '' && IN_ADDRESS.includes(sign))) return false;
  return before !== '.' && !(after === '.' && isInWord(next));
}

/** The text of an address without its escapes: `Lena%20is` and `Lena+is` are words. */
function decoded(text: string): string {
  let out = text;
  if (normalizeAddress(text.trim()) !== null) out = out.split('+').join(' ');
  if (!out.includes('%')) return out;
  try {
    return decodeURIComponent(out);
  } catch {
    // A broken escape: read the whole ones.
    return out.replace(/(?:%[0-9a-f]{2})+/gi, (part) => Buffer.from(part.split('%').join(''), 'hex').toString('utf8'));
  }
}

/** The long numbers of a text as their digits: in one row, as a large amount, or written like a phone or a card. */
function longNumbers(text: string): string[] {
  // `320 500` can be two numbers; `1 250 000` is one.
  const isOne = (run: { parts: string[]; start: number; end: number }): boolean =>
    run.parts.length !== 2 || !text.slice(run.start, run.end).includes(' ');
  const found = numbersIn(text)
    .filter((run) => run.digits.length >= LONG_NUMBER && isOne(run))
    .map((run) => run.digits);
  let group: DigitRun[] = [];
  const close = (): void => {
    const first = group[0];
    if (group.length > 1 && first !== undefined && !isDate(text, group)) {
      const isPhone = first.digits.startsWith('0') || text[first.start - 1] === '+';
      const isCard = group.length >= 3 && group.slice(0, -1).every((run) => run.digits.length === 4);
      const digits = group.map((run) => run.digits).join('');
      if ((isPhone || isCard) && digits.length >= LONG_NUMBER) found.push(digits);
    }
    group = [];
  };
  for (const run of digitRuns(text)) {
    const last = group.at(-1);
    if (last !== undefined && !/^[\s.\-/()]{1,2}$/.test(between(text, last, run))) close();
    group.push(run);
  }
  close();
  return found;
}

function isDate(text: string, group: readonly DigitRun[]): boolean {
  const [a, b, c] = group.map((run) => run.digits.length);
  if (group.length !== 3 || between(text, group[0], group[1]).trim() === '') return false;
  return (a === 4 && b <= 2 && c <= 2) || (a <= 2 && b <= 2 && (c === 4 || c === 2));
}

/** Each row of {@link NOTE_WORDS} words that has a real one in it. */
function rowsOf(words: readonly Word[]): Set<string> {
  const rows = new Set<string>();
  for (let from = 0; from < words.length; from++) {
    let count = 0;
    let end = from;
    while (end < words.length && count < NOTE_WORDS) count += words[end++].cjk ? 0.5 : 1;
    if (count < NOTE_WORDS) break;
    const row = words.slice(from, end);
    if (row.some(isTelling)) rows.add(row.map((word) => word.text).join(' '));
  }
  return rows;
}

function isTelling(word: Word): boolean {
  return word.cjk ? !EMPTY_CJK.has(word.text) : !EMPTY_WORDS.has(word.text);
}

// ---- Addresses out -----------------------------------------------------------------------------------------------

/** The text without its web addresses: with a scheme, with `www.`, or a site with a path. A bare name stays. */
export function withoutAddresses(text: string): string {
  return text
    .replace(/\[([^[\]]*)\]\([^()\s]*\)/g, '$1')
    .split(/(\s+)/)
    .map((part) => (part.includes('/') || /www\./i.test(part) ? withoutAddress(part) : part))
    .join('')
    .replace(/[ \t]{2,}/g, ' ')
    .trim();
}

function withoutAddress(word: string): string {
  const cut = word.search(/[a-z][a-z0-9+.-]*:\/\/|www\.|(?:[\p{L}\p{N}-]+\.)+\p{L}{2,}\//iu);
  if (cut === -1) return word;
  // What stands around it stays: `(https://…).` leaves nothing worth a word.
  return word.slice(0, cut).replace(/^[\p{P}\p{S}]+|[\p{P}\p{S}]+$/gu, '');
}
