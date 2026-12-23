/**
 * The words of a text in the languages of `intent-words.ts`: which of them say what it is about, which say no, and
 * where its sentences end.
 */

import { isCjk } from './json-text.js';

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

/** A word without its accents. */
export function plain(word: string): string {
  return word
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replaceAll('ß', 'ss')
    .replaceAll('æ', 'ae')
    .replaceAll('œ', 'oe');
}

/** Two characters of Chinese, Japanese or Korean text count as one word. */
export function wordCount(words: readonly Word[]): number {
  return words.reduce((sum, word) => sum + (word.cjk ? 0.5 : 1), 0);
}

// ---- Words that say what a text is about -------------------------------------------------------------------------

/** Words that say nothing about what a sentence is about. */
export const EMPTY_WORDS: ReadonlySet<string> = new Set(
  [
    'the a an and or but of to in on at for from by with as is are was were be been am it its this that these those i im',
    'me my mine you your he she his her him they them their we us our not no do does did dont have has had will would can',
    'could should must may if so than then there here what when who how which all any some more most very just also only',
    'about into out up down over under again user users wants likes want like please',
    'der die das den dem des ein eine einen einem einer eines und oder aber von zu im am auf für mit aus bei nach gegen ist sind',
    'war waren sein bin hat haben hatte ich mich mir mein meine meinen meiner meinem du dich dir dein deine er sie es wir',
    'uns unser ihr ihm ihn ihre ihren nicht kein keine wird werden will möchte kann muss soll wenn dass als wie auch nur',
    'noch schon sehr immer nutzer nutzers benutzer benutzers bitte',
    'le la les un une des du de et ou mais dans sur pour par avec est sont était je jai moi mon ma mes tu toi ton ta tes',
    'il elle on nous vous ils elles ne pas que qui se sa son ses leur ce cette ces au aux plus très utilisateur',
    'el los las una unos unas y o pero del al en con por para es son era soy yo mi mis tu tus su sus se lo le les no muy',
    'más usuario usuaria que como',
    'il lo gli i uno e ed o ma di da in con su per tra è sono era io mio mia miei mie tuo tua suo sua si non che chi come',
    'più molto utente nutzerin benutzerin utilisatrice usuária utilizador utilizadora gebruikster della dello dei degli delle nel nella sul sulla al alla',
    'os as um uma uns umas do da dos das no na nos nas em com por para é são eu meu minha meus minhas seu sua não mais',
    'muito usuário',
    'de het een en of maar van te in op aan voor met uit bij naar is zijn was ik mij me mijn je jij jouw hij zij ze wij we',
    'ons niet geen wordt worden wil kan moet dat die dit deze als ook gebruiker gebruikers',
  ].flatMap((line) => line.split(' ')),
);

/** Kana that only hold a sentence together, and the most common particles of Chinese and Korean text. */
export const EMPTY_CJK: ReadonlySet<string> = new Set(
  'はがのをにへとでもやからまでですますしたいるあこれそれの的了是在我你他她们有和就不也都很这那을를이가은는에의도',
);

/** Names that are an empty word too: `mia` is Italian for "my". With a capital letter they are a name. */
const NAMES = new Set(['mia', 'will']);
/** "Will you…" asks and "Mia madre" is "my mother": no names. */
const NO_NAME_BEFORE = new Set(
  (
    'you i he she it we they not the this that there my your our his her their a an ich er sie es wir nicht der die das ' +
    'man madre sorella figlia moglie nonna zia'
  ).split(' '),
);

/** French and Italian write a little word and its noun as one: "l'utilisateur", "n'aime", "dell'amico". */
const ELISION = /^(?:[cdjlmnst]|qu|un|(?:da|de|ne|su)?ll|all)['’ʼ](?=\p{L}{3})/iu;

/** The words of a text without the little one before an apostrophe. Their places stay. */
export function bareWords(text: string): Word[] {
  return wordsOf(text).map((word) => {
    const [little] = ELISION.exec(text.slice(word.start, word.end)) ?? [''];
    return little === '' ? word : { ...word, text: word.text.slice(little.length - 1) };
  });
}

export function hasCapital(word: Word, text: string): boolean {
  return /^\p{Lu}/u.test(text.slice(word.start, word.end).replace(ELISION, ''));
}

/** The words that say something about the text, whole and in their order, without Chinese, Japanese and Korean ones. */
export function tellingWords(text: string, words = bareWords(text)): Word[] {
  return words.filter((word, i) => {
    if (word.cjk || word.text.length < 2) return false;
    if (!EMPTY_WORDS.has(word.text)) return true;
    return NAMES.has(word.text) && hasCapital(word, text) && !NO_NAME_BEFORE.has(words[i + 1]?.text);
  });
}

/** A word long enough to be known by its start: `allergic` and `allergies`, `Vegetarier` and `vegetarisch`. */
const STEM = 6;

export function cutWord(word: string): string {
  return word.length > STEM ? word.slice(0, STEM) : word;
}

/** Endings of a word, and the letters that are left without them at least. `in` is "ing" in a word that was cut. */
const ENDINGS: ReadonlyArray<readonly [ending: string, left: number]> = [
  ['s', 3],
  ...['es', 'e', 'en', 'n', 'er', 'ed', 't', 'st', 'te', 'ing', 'in'].map((ending) => [ending, 4] as const),
];

function withoutEndings(word: string): string[] {
  const shorter = ENDINGS.filter(([ending, left]) => word.endsWith(ending) && word.length - ending.length >= left);
  return [word, ...shorter.map(([ending]) => word.slice(0, -ending.length))];
}

/** How many letters two words have in common from their start. */
function commonStart(a: string, b: string): number {
  let same = 0;
  while (same < Math.min(a.length, b.length) && a[same] === b[same]) same++;
  return same;
}

/** One word with two endings: "night" and "nights", "smokes" and "smoking", "wohne" and "wohnt". Not "car" and "carpet". */
export function sameWord(a: string, b: string): boolean {
  if (a === b || commonStart(a, b) < 3) return a === b;
  const forms = withoutEndings(b);
  return withoutEndings(a).some((form) => forms.includes(form));
}

/** Two forms of one word, more freely: "vivo" and "vive", or a short word at the start of a longer one. */
export function sameStart(a: string, b: string): boolean {
  if (sameWord(a, b)) return true;
  const short = Math.min(a.length, b.length);
  const same = commonStart(a, b);
  if (same < 3) return false;
  const isEnding = a.length === b.length && /^[aeiou]{2}$/.test(a[same] + b[same]);
  return same >= (short > 4 || isEnding ? short - 1 : short);
}

/**
 * What a text is about: its real words, its numbers of two or more digits ("I'm 42" has nothing else), and pairs of
 * characters of Chinese, Japanese and Korean text.
 */
export function realWords(text: string): Set<string> {
  const words = bareWords(text);
  return new Set([...tellingWords(text, words).map((word) => cutWord(word.text)), ...pairsOf(words)]);
}

/** How many real words of `text` are in `words`, also with another ending. */
export function sharedWords(text: string, words: string): number {
  const known = realWords(words);
  const all = [...known];
  return [...realWords(text)].filter((word) => known.has(word) || all.some((other) => sameWord(word, other))).length;
}

function pairsOf(words: readonly Word[]): string[] {
  return words.flatMap((word, i) => {
    const next = words[i + 1];
    if (!word.cjk || next === undefined || !next.cjk || next.start !== word.end) return [];
    return EMPTY_CJK.has(word.text) && EMPTY_CJK.has(next.text) ? [] : [word.text + next.text];
  });
}

// ---- Words that say no -------------------------------------------------------------------------------------------

/** Words that turn a sentence around, without apostrophes. */
export const NEGATIONS: ReadonlySet<string> = new Set(
  (
    'not never no neither nor stop dont cant cannot wont didnt doesnt isnt arent wasnt shouldnt without nicht nie niemals kein keine ' +
    'keinen ohne ne pas jamais sans nunca jamás sin non mai senza não nao nunca sem niet nooit geen zonder'
  ).split(' '),
);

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

/** How often a text says no. */
export function negations(text: string): number {
  return (
    wordsOf(text).filter((word) => NEGATIONS.has(word.text)).length +
    NEGATIONS_CJK.filter((part) => text.includes(part)).length
  );
}

// ---- Sentences ---------------------------------------------------------------------------------------------------

export interface Part {
  text: string;
  start: number;
  end: number;
}

const SENTENCES = new Intl.Segmenter('en', { granularity: 'sentence' });

/** The sentences of a text. A single letter or a title with a full stop (`z. B.`, `Dr.`) ends none. */
export function sentencesOf(text: string): Part[] {
  const out: Part[] = [];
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
