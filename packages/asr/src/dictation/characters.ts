// Every pattern here tests one code point; text is scanned by hand.
const LETTER = /\p{L}/u;
const WORD_CHARACTER = /[\p{L}\p{N}\p{M}]/u;
const MARK = /[\p{P}\p{S}]/u;
const ACCENT = /\p{M}/u;
const KANA = /[\p{Script=Hiragana}\p{Script=Katakana}]/u;
const CJK = /[\p{Script=Han}\p{Script=Hangul}\p{Script=Hiragana}\p{Script=Katakana}]/u;
const UNSPACED = /[\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}\u3000-\u303f\uff00-\uffef]/u;

export const isLetter = (ch: string) => LETTER.test(ch);
export const isWordCharacter = (ch: string) => WORD_CHARACTER.test(ch);
/** Punctuation or a symbol. */
export const isMark = (ch: string) => MARK.test(ch);
/** A sign that belongs to the letter before it. */
export const isAccent = (ch: string) => ACCENT.test(ch);
export const isKana = (ch: string) => KANA.test(ch);
export const isSpace = (ch: string) => ch.trim() === '';
export const isCjk = (ch: string) => CJK.test(ch);
/** Written without spaces between words, or full-width punctuation. */
export const isUnspaced = (ch: string) => CJK.test(ch) || UNSPACED.test(ch);

/** The text without case, white space, punctuation and symbols, for comparing. */
export function fold(text: string): string {
  let out = '';
  for (const ch of text) if (!isSpace(ch) && !isMark(ch)) out += ch.toLowerCase();
  return out;
}

/** What a speaker says while thinking, folded; a longer one stands before its own start. */
const FILLERS = [
  'youknow imean sortof kindof like well so erm er uhm uh umm um hmm hm mhm mm ähm äh eh euh ah oh este',
  'эм э ну 那个 那個 这个 這個 就是 嗯 呃 额 啊 哦 唔 えーと えっと えー あのー あの その うーん 음 어 그',
].flatMap((words) => words.split(' '));

/** Whether nothing with a meaning is said. */
export function onlyFillers(text: string): boolean {
  let rest = fold(text);
  while (rest) {
    const filler = FILLERS.find((word) => rest.startsWith(word));
    if (filler === undefined) return false;
    rest = rest.slice(filler.length);
  }
  return true;
}

/** The words of a text, split at any white space. */
export function fields(text: string): string[] {
  const words: string[] = [];
  let word = '';
  for (const ch of text) {
    if (!isSpace(ch)) word += ch;
    else if (word) {
      words.push(word);
      word = '';
    }
  }
  if (word) words.push(word);
  return words;
}

/**
 * The part of the words that `test` accepts, and how many words there are.
 * One ideograph, kana or Hangul syllable weighs as much as one word of an alphabet,
 * so names and links do not outweigh a translation.
 */
export function share(text: string, test: (ch: string) => boolean): { part: number; words: number } {
  let words = 0;
  let accepted = 0;
  let inWord = false;
  for (const ch of text) {
    if (!isLetter(ch)) {
      inWord = false;
      continue;
    }
    const cjk = isCjk(ch);
    if (cjk || !inWord) {
      words++;
      if (test(ch)) accepted++;
    }
    inWord = !cjk;
  }
  return { part: words ? accepted / words : 0, words };
}

export function byteLength(text: string): number {
  return new TextEncoder().encode(text).length;
}
