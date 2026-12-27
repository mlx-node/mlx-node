// Adapted from Voxt internal/dict/alias.go and internal/asr/prompt.go (Apache-2.0, see ../../NOTICE).
import { fields, isAccent, isSpace, isUnspaced, isWordCharacter } from './characters.js';
import type { DictationTerm } from './compose.js';

/** The most characters a speech server takes as its prompt. */
const MAX_PROMPT = 4096;

interface Pattern {
  /** The words of an alias or a term, each a list of case-folded characters. */
  words: string[][];
  /** What to write instead; undefined keeps the words as they are. */
  term?: string;
  size: number;
}

// The first step makes ẞ and ß one letter.
const foldCase = (ch: string) => ch.toLowerCase().toUpperCase().toLowerCase();

/** A letter, vowel sign or digit of a script that separates its words with spaces. */
const joinsWord = (ch: string | undefined) => !!ch && isWordCharacter(ch) && !isUnspaced(ch);

/**
 * Write each term for its aliases, which are what speech recognition hears for it. Aliases match whole words in
 * any case, and anywhere in a script without spaces, such as Chinese or Thai. The longest match wins, then the first term.
 */
export function replaceAliases(text: string, glossary: readonly DictationTerm[] = []): string {
  const patterns: Pattern[] = [];
  function add(phrase: string, term?: string) {
    const words = fields(phrase).map((word) => Array.from(word, foldCase));
    if (words.length) patterns.push({ words, term, size: words.flat().length + words.length - 1 });
  }
  for (const entry of glossary) {
    const term = entry.term.trim();
    if (!term) continue;
    const aliases = (entry.aliases ?? []).filter(
      (alias) => alias.trim() && Array.from(alias.trim(), foldCase).join('') !== Array.from(term, foldCase).join(''),
    );
    for (const alias of aliases) add(alias, term);
    // A term written right must stay, also when it contains an alias.
    if (aliases.length) add(term);
  }
  patterns.sort((a, b) => b.size - a.size);
  const byFirst = Map.groupBy(patterns, (pattern) => pattern.words[0][0]);
  if (!byFirst.size) return text;

  const chars = Array.from(text);
  const folded = chars.map(foldCase);
  /** Where a match at `start` ends; -1 for none. */
  function matchEnd({ words }: Pattern, start: number): number {
    let at = start;
    for (const [i, word] of words.entries()) {
      if (i > 0) {
        const gap = at;
        while (at < chars.length && isSpace(chars[at])) at++;
        if (at === gap) return -1;
      }
      for (const ch of word) if (folded[at++] !== ch) return -1;
    }
    if (joinsWord(chars[start]) && joinsWord(chars[start - 1])) return -1;
    const next = chars[at];
    if (next === undefined) return at;
    if ((joinsWord(chars[at - 1]) && joinsWord(next)) || isAccent(next)) return -1;
    // "don't" is one word, but the name in "Don's" is a word of its own.
    if ("'’".includes(next) && folded[at + 1] === 't' && !joinsWord(chars[at + 2])) return -1;
    return at;
  }
  let result = '';
  for (let at = 0; at < chars.length;) {
    let next = at + 1;
    let written = chars[at];
    for (const pattern of byFirst.get(folded[at]) ?? []) {
      const end = matchEnd(pattern, at);
      if (end < 0) continue;
      next = end;
      written = pattern.term ?? chars.slice(at, end).join('');
      break;
    }
    result += written;
    at = next;
  }
  return result;
}

/** The terms for the speech model's prompt, one per line. Aliases stay out: they are what it gets wrong. */
export function recognizerPrompt(glossary: readonly DictationTerm[] = []): string | undefined {
  const seen = new Set<string>();
  let prompt = '';
  let size = 0;
  for (const entry of glossary) {
    const term = fields(entry.term).join(' ');
    const key = term.toLowerCase();
    if (!term || seen.has(key)) continue;
    seen.add(key);
    const line = (prompt && '\n') + term;
    // A form sends a line break as two characters, and the server counts both.
    size += Array.from(line).length + (prompt ? 1 : 0);
    if (size > MAX_PROMPT) break;
    prompt += line;
  }
  return prompt || undefined;
}
