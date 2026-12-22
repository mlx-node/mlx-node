/**
 * What the user's typed words prove, decided in code: whether a note rests on them, which sentence of theirs a rule is,
 * and whether a text for the web would carry something out of the notes. Only typed text may be given here as typed.
 */

import { scanAddresses, scanBareHosts } from '../chat/agent/address-ledger.js';
import { normalizeAddress } from '../chat/web/ledger-file.js';
import { capChars } from '../chat/web/normalize.js';
import { isCjk } from './json-text.js';
import { type NoteKind, PERSONAL_LIMITS } from './types.js';

// ---- Words -------------------------------------------------------------------------------------------------------

export interface Word {
  /** Lower case, without marks of writing: `Don’t` is `dont`. One character for Chinese, Japanese and Korean text. */
  text: string;
  /** Its place in the text. */
  start: number;
  end: number;
  cjk: boolean;
}

const WORD_CHAR = /[\p{L}\p{N}\p{M}]/u;
const APOSTROPHES = "'’‘ʼ`´";

/** The words of a text. Letter case, quote marks, punctuation and spaces do not count. */
export function wordsOf(text: string): Word[] {
  const words: Word[] = [];
  let open: Word | null = null;
  let at = 0;
  for (const ch of text) {
    const start = at;
    at += ch.length;
    if (isCjk(ch.codePointAt(0) ?? 0)) {
      open = null;
      words.push({ text: ch.normalize('NFKC'), start, end: at, cjk: true });
    } else if (WORD_CHAR.test(ch)) {
      if (open === null) {
        open = { text: '', start, end: at, cjk: false };
        words.push(open);
      }
      open.text += ch;
      open.end = at;
    } else if (!APOSTROPHES.includes(ch)) open = null;
  }
  for (const word of words) if (!word.cjk) word.text = word.text.normalize('NFKC').toLowerCase();
  return words;
}

/** Two characters of Chinese, Japanese or Korean text count as one word. */
export function wordCount(words: readonly Word[]): number {
  return words.reduce((sum, word) => sum + (word.cjk ? 0.5 : 1), 0);
}

/** Words that say nothing about what a sentence is about, in the languages of `intent-words.ts`. */
const EMPTY_WORDS = new Set(
  [
    'the a an and or but of to in on at for from by with as is are was were be been am it its this that these those i im',
    'me my mine you your he she his her him they them their we us our not no do does did dont have has had will would can',
    'could should must may if so than then there here what when who how which all any some more most very just also only',
    'about into out up down over under again user users wants likes want like please',
    'der die das den dem des ein eine einen einem einer eines und oder aber von zu im am auf für mit aus bei nach ist sind',
    'war waren sein bin hat haben hatte ich mich mir mein meine meinen meiner meinem du dich dir dein deine er sie es wir',
    'uns unser ihr ihm ihn ihre ihren nicht kein keine wird werden will möchte kann muss soll wenn dass als wie auch nur',
    'noch schon sehr immer nutzer benutzer bitte',
    'le la les un une des du de et ou mais dans sur pour par avec est sont était je jai moi mon ma mes tu toi ton ta tes',
    'il elle on nous vous ils elles ne pas que qui se sa son ses leur ce cette ces au aux plus très utilisateur',
    'el los las una unos unas y o pero del al en con por para es son era soy yo mi mis tu tus su sus se lo le les no muy',
    'más usuario usuaria que como',
    'il lo gli i uno e ed o ma di da in con su per tra è sono era io mio mia miei mie tuo tua suo sua si non che chi come',
    'più molto utente della dello dei degli delle nel nella sul sulla al alla',
    'os as um uma uns umas do da dos das no na nos nas em com por para é são eu meu minha meus minhas seu sua não mais',
    'muito usuário',
    'de het een en of maar van te in op aan voor met uit bij naar is zijn was ik mij me mijn je jij jouw hij zij ze wij we',
    'ons niet geen wordt worden wil kan moet dat die dit deze als ook gebruiker',
  ].flatMap((line) => line.split(' ')),
);

/** Kana that only hold a sentence together, and the most common particles of Chinese and Korean text. */
const EMPTY_CJK = new Set(
  'はがのをにへとでもやからまでですますしたいるあこれそれの的了是在我你他她们有和就不也都很这那을를이가은는에의도',
);

/** A word long enough to be known by its start: `allergic` and `allergies`, `Vegetarier` and `vegetarisch`. */
const STEM = 6;

/**
 * What a text is about: its real words, its numbers of two or more digits ("I'm 42" has nothing else), and pairs of
 * characters of Chinese, Japanese and Korean text.
 */
export function realWords(text: string): Set<string> {
  const found = new Set<string>();
  const words = wordsOf(text);
  words.forEach((word, i) => {
    if (word.cjk) {
      const next = words[i + 1];
      if (next === undefined || !next.cjk || next.start !== word.end) return;
      if (!EMPTY_CJK.has(word.text) || !EMPTY_CJK.has(next.text)) found.add(word.text + next.text);
      return;
    }
    if (word.text.length < 2 || EMPTY_WORDS.has(word.text)) return;
    found.add(word.text.length > STEM ? word.text.slice(0, STEM) : word.text);
  });
  return found;
}

const NEGATIONS_CJK = [
  '不',
  '没',
  '沒',
  '别',
  '別',
  '勿',
  'ない',
  'なく',
  'ません',
  '禁止',
  '안',
  '않',
  '못',
  '말아',
  '마세요',
];

/** Words that turn a sentence around, without apostrophes, in the languages of `intent-words.ts`. */
export const NEGATIONS: ReadonlySet<string> = new Set(
  (
    'not never no stop dont cant wont didnt doesnt isnt arent wasnt shouldnt without nicht nie kein keine keinen ohne ne pas ' +
    'jamais sans nunca jamás sin non mai senza não nao nunca sem niet nooit geen zonder'
  ).split(' '),
);

/** How often a text says no. */
function negations(text: string): number {
  return (
    wordsOf(text).filter((word) => NEGATIONS.has(word.text)).length +
    NEGATIONS_CJK.filter((part) => text.includes(part)).length
  );
}

/** `known` says all that `text` says: its real words, numbers and addresses, and neither turns the other around. */
export function saysAlready(known: string, text: string): boolean {
  const words = realWords(text);
  if (words.size === 0) return flat(known) === flat(text);
  return shared(text, known) === words.size && coveredBy(text, known) && negations(text) === negations(known);
}

type Lasting = { text: string; expiresAt: number | null };

/** Nothing is lost without `note`: `known` says all of it and stays at least as long. */
export function makesNeedless(known: Lasting, note: Lasting): boolean {
  const lasts = known.expiresAt === null || (note.expiresAt !== null && note.expiresAt <= known.expiresAt);
  return lasts && saysAlready(known.text, note.text);
}

/**
 * Two notes can be about one thing: at least half of the shorter one's real words are in the other. "Lena lives in
 * Graz" can take the place of "Lena lives in Vienna", and never of "Lena is allergic to nuts".
 */
export function sameMatter(a: string, b: string): boolean {
  const both = shared(a, b);
  return both > 0 && both * 2 >= Math.min(realWords(a).size, realWords(b).size);
}

/** Words that say that something is no longer as it was. */
const CHANGES = new Set(
  (
    'now anymore longer instead moved changed switched became stopped quit actually sold left ended cancelled canceled ' +
    'gone gave died separated divorced retired verkauft gekündigt beendet abgesagt gestorben getrennt aufgehört ' +
    'vendu quitté arrêté fini annulé vendido dejé terminado cancelado venduto lasciato finito verkocht gestopt ' +
    'jetzt mehr stattdessen umgezogen inzwischen nunmehr gewechselt maintenant désormais plus déménagé changé ' +
    'ahora mudé mudó cambié cambió adesso ormai cambiato trasferito agora mudou mudei nu voortaan verhuisd veranderd'
  ).split(' '),
);
const CHANGES_CJK = ['现在', '不再', '改成', '改为', '搬到', '今は', 'もう', '変わ', '引っ越', '이제', '바뀌', '이사'];
/** Words that say that something comes on top. */
const ADDS = new Set(
  'also too additionally another auch zusätzlich noch aussi también además anche pure também ook'.split(' '),
);
const ADDS_CJK = ['也', '还', '另外', 'も', '도 '];

/**
 * The user says that something changed: "I live in Graz now". "Lena is allergic to eggs" does not, and neither does
 * "Lena is now also allergic to eggs". A language that is not listed counts as no change, so nothing is lost.
 */
export function saysChange(quote: string): boolean {
  const words = wordsOf(quote);
  const text = quote.toLowerCase();
  const has = (set: ReadonlySet<string>, parts: readonly string[]): boolean =>
    words.some((word) => set.has(word.text)) || parts.some((part) => text.includes(part));
  if (has(ADDS, ADDS_CJK) && !text.includes('もう')) return false;
  return has(CHANGES, CHANGES_CJK) || negations(quote) > 0;
}

function flat(text: string): string {
  return wordsOf(text)
    .map((word) => word.text)
    .join(' ');
}

/** The two texts have a real word in common. */
export function sharesWord(text: string, words: string): boolean {
  const known = realWords(words);
  for (const word of realWords(text)) if (known.has(word)) return true;
  return false;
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

/** Every number of `text` is in `words`. `18:00` rests on "at 18" and on "6 pm". */
function numbersCovered(text: string, words: string): boolean {
  const typed = words.normalize('NFKC');
  const known = new Set([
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

/** Every number, web address and email of `text` is in `words`. */
export function coveredBy(text: string, words: string): boolean {
  if (!numbersCovered(text, words)) return false;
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

/**
 * Whether the user's typed words carry a note that the agent wants to save. `typed`: what the user typed in this
 * session, oldest first, the message of this turn last. Null: not the user's words.
 */
export function noteEvidence(
  note: { kind: NoteKind; text: string; quote: string | null },
  typed: readonly string[],
): Evidence | null {
  const sources = wordsBehind(note.quote, typed);
  const all = sources.join('\n');
  if (!coveredBy(note.text, all) || !sharesWord(note.text, all)) return null;
  // With two messages the one that says more of it is the quote.
  const best = sources.reduce((a, b) => (shared(note.text, b) > shared(note.text, a) ? b : a));
  const found = note.quote === null ? null : findWords(best, note.quote);
  if (note.kind === 'rule') return asRule(ownSentence(best, found, note.text));
  const quotes = [ownSentence(best, found, note.text), best];
  if (found !== null) quotes.unshift(best.slice(found.start, found.end));
  // The shortest of them that carries the note by itself; a number can stand in the other message.
  const quote = quotes.find((words) => coveredBy(note.text, words) && sharesWord(note.text, words)) ?? best;
  return { text: note.text.trim(), quote: clipped(quote, PERSONAL_LIMITS.quote) };
}

/**
 * The same for a note of the memory writer, which has to bring the exact words: every number and address of the note is
 * in the quote itself.
 */
export function writerEvidence(
  note: { kind: NoteKind; text: string; quote: string },
  message: string,
): Evidence | null {
  const found = findWords(message, note.quote);
  if (found === null) return null;
  const quote = message.slice(found.start, found.end);
  if (!coveredBy(note.text, quote) || !sharesWord(note.text, quote)) return null;
  if (note.kind === 'rule') return asRule(ownSentence(message, found, note.text));
  return { text: note.text.trim(), quote: clipped(quote, PERSONAL_LIMITS.quote) };
}

/** The message the quote is in, the newest first; else this turn's, with the one before it when it is short. */
function wordsBehind(quote: string | null, typed: readonly string[]): string[] {
  if (quote !== null) {
    const message = typed.findLast((text) => findWords(text, quote) !== null);
    if (message !== undefined) return [message];
  }
  const last = typed.at(-1) ?? '';
  return wordCount(wordsOf(last)) < SHORT_MESSAGE ? [typed.at(-2) ?? '', last] : [last];
}

function shared(text: string, words: string): number {
  const known = realWords(words);
  return [...realWords(text)].filter((word) => known.has(word)).length;
}

function asRule(sentence: string): Evidence | null {
  const words = sentence.trim();
  if (words === '') return null;
  return { text: clipped(words, PERSONAL_LIMITS.noteText), quote: clipped(words, PERSONAL_LIMITS.quote) };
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
    const count = shared(note, row.text);
    if (count > most) {
      best = row.text;
      most = count;
    }
  }
  return best.trim();
}

const SENTENCES = new Intl.Segmenter('en', { granularity: 'sentence' });

/** The sentences of a text. A single letter or a title with a full stop (`z. B.`, `Dr.`) ends none. */
export function sentencesOf(text: string): Array<{ text: string; start: number; end: number }> {
  const out: Array<{ text: string; start: number; end: number }> = [];
  for (const { segment, index } of SENTENCES.segment(text)) {
    const last = out.at(-1);
    if (last !== undefined && endsInShortForm(last.text)) {
      last.end = index + segment.length;
      last.text = text.slice(last.start, last.end);
    } else out.push({ text: segment, start: index, end: index + segment.length });
  }
  return out;
}

function endsInShortForm(sentence: string): boolean {
  return /(?:^|[\s(.])(?:\p{L}|dr|mr|mrs|ms|st|nr|ca|sr|sra|jr|vs)\.\s*$/iu.test(sentence) && !sentence.includes('\n');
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
  if (rows.size === 0) return null;
  const isRepeated = (note: string): boolean => [...rowsOf(wordsOf(note))].some((row) => rows.has(row));
  return input.notes.some((note) => isRepeated(note.text) || isRepeated(note.quote ?? '')) ? 'note' : null;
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
