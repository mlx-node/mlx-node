/**
 * The program a shell command line runs, read with a hand-written scan (no regex), and the brand whose mark a command
 * row shows for it. Only the first word of the first pipeline counts: `git log | head` is git, `head | git` is head.
 */

import { isAsciiDigit } from './text-scan';

export type CommandBrand =
  | 'github'
  | 'firecrawl'
  | 'git'
  | 'nodejs'
  | 'npm'
  | 'docker'
  | 'rust'
  | 'vite'
  | 'viteplus'
  | 'vitest'
  | 'oxc'
  | 'bun'
  | 'xcode'
  | 'python'
  | 'powershell'
  | 'wsl';

const BRANDS: ReadonlyMap<string, CommandBrand> = new Map<string, CommandBrand>([
  ['gh', 'github'],
  ['firecrawl', 'firecrawl'],
  ['git', 'git'],
  ['node', 'nodejs'],
  ['nodejs', 'nodejs'],
  ['npm', 'npm'],
  ['npx', 'npm'],
  ['docker', 'docker'],
  ['docker-compose', 'docker'],
  ['cargo', 'rust'],
  ['vite', 'vite'],
  ['vp', 'viteplus'],
  ['vitest', 'vitest'],
  ['oxlint', 'oxc'],
  ['oxfmt', 'oxc'],
  ['oxnode', 'oxc'],
  ['bun', 'bun'],
  ['bunx', 'bun'],
  ['xcodebuild', 'xcode'],
  ['xcrun', 'xcode'],
  ['xcode-select', 'xcode'],
  ['powershell', 'powershell'],
  ['pwsh', 'powershell'],
  ['wsl', 'wsl'],
  ['wslg', 'wsl'],
]);

/** Words that run the next word as the program; the dash options right after them are theirs. */
const WRAPPERS = new Set(['env', 'sudo', 'time']);

/** Characters a backslash escapes inside double quotes; before any other, the backslash stays. */
const QUOTED_ESCAPES = new Set(['"', '\\', '$', '`', '\n']);

interface Word {
  /** The word with its quotes and escapes taken out. */
  text: string;
  /** The word as written. */
  raw: string;
}

interface Segment {
  words: Word[];
  /** The segment ended with `&&`, `;` or a line break, so the next one runs after it. */
  chains: boolean;
  /** Where the next segment starts; null at the end of the line. */
  next: number | null;
}

/** ASCII letter or `_`. */
function isNameStart(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return code === 0x5f || (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

/** `NAME=value` with a plain shell name before the `=`: a variable for the command, not the command. */
function isAssignment(raw: string): boolean {
  const eq = raw.indexOf('=');
  if (eq <= 0 || !isNameStart(raw[0]!)) return false;
  for (let i = 1; i < eq; i += 1) {
    const ch = raw[i]!;
    if (!isNameStart(ch) && !isAsciiDigit(ch)) return false;
  }
  return true;
}

/** The words from `from` up to the first `|`, `||`, `;`, `&`, `&&` or line break outside quotes. */
function readSegment(line: string, from: number): Segment {
  const words: Word[] = [];
  let text = '';
  let start = -1;
  const finish = (end: number): void => {
    if (start !== -1) words.push({ text, raw: line.slice(start, end) });
    text = '';
    start = -1;
  };
  const end = (at: number, chains: boolean, next: number): Segment => {
    finish(at);
    return { words, chains, next: next < line.length ? next : null };
  };
  let i = from;
  while (i < line.length) {
    const ch = line[i]!;
    if (ch === "'") {
      if (start === -1) start = i;
      const close = line.indexOf("'", i + 1);
      const stop = close === -1 ? line.length : close;
      text += line.slice(i + 1, stop);
      i = stop + 1;
      continue;
    }
    if (ch === '"') {
      if (start === -1) start = i;
      i += 1;
      while (i < line.length && line[i] !== '"') {
        if (line[i] === '\\' && i + 1 < line.length && QUOTED_ESCAPES.has(line[i + 1]!)) {
          if (line[i + 1] !== '\n') text += line[i + 1];
          i += 2;
          continue;
        }
        text += line[i];
        i += 1;
      }
      i += 1;
      continue;
    }
    if (ch === '\\') {
      // A backslash before a line break joins the two lines.
      if (i + 1 < line.length && line[i + 1] !== '\n') {
        if (start === -1) start = i;
        text += line[i + 1];
      }
      i += 2;
      continue;
    }
    if (ch === '\n' || ch === ';') return end(i, true, i + 1);
    if (ch === '|') return end(i, false, line[i + 1] === '|' ? i + 2 : i + 1);
    if (ch === '&') {
      if (line[i + 1] === '&') return end(i, true, i + 2);
      // `2>&1` and `&>file` are redirections, not a background `&`.
      const redirect = line[i - 1] === '>' || line[i - 1] === '<' || line[i + 1] === '>';
      if (!redirect) return end(i, false, i + 1);
    } else if (ch === ' ' || ch === '\t') {
      finish(i);
      i += 1;
      continue;
    }
    if (start === -1) start = i;
    text += ch;
    i += 1;
  }
  return end(line.length, false, line.length);
}

/** The first word that is not a variable, a wrapper or a wrapper's dash option. */
function programWord(words: readonly Word[]): string | null {
  let wrapped = false;
  for (const word of words) {
    if (isAssignment(word.raw)) continue;
    if (wrapped && word.text.startsWith('-')) continue;
    if (WRAPPERS.has(word.text)) {
      wrapped = true;
      continue;
    }
    return word.text;
  }
  return null;
}

function baseName(path: string): string | null {
  const slash = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'));
  const name = path.slice(slash + 1);
  return name === '' ? null : name;
}

const WINDOWS_EXTS = ['.exe', '.cmd', '.bat'];

function normalizeProgramName(program: string): string {
  const lower = program.toLowerCase();
  for (const ext of WINDOWS_EXTS) {
    if (lower.endsWith(ext) && lower.length > ext.length) {
      return lower.slice(0, lower.length - ext.length);
    }
  }
  return program;
}

/**
 * The base name of the program a command line runs (`/usr/bin/git` is `git`), past leading `NAME=value` words,
 * `env` / `sudo` / `time`, and `cd <dir> &&` or `cd <dir>;`. Null when the line has no first word.
 */
export function commandProgram(line: string): string | null {
  let at: number | null = 0;
  while (at !== null) {
    const segment = readSegment(line, at);
    const program = programWord(segment.words);
    if (program !== 'cd' || !segment.chains || segment.next === null) {
      return program === null ? null : baseName(program);
    }
    at = segment.next;
  }
  return null;
}

/** `python` alone or followed by a version: `python3`, `python3.12`. */
function isPythonName(name: string): boolean {
  if (!name.startsWith('python')) return false;
  const version = name.slice('python'.length);
  if (version === '') return true;
  if (!isAsciiDigit(version[0]!)) return false;
  for (const ch of version) if (!isAsciiDigit(ch) && ch !== '.') return false;
  return true;
}

/** The brand whose mark a command row shows for this program, or null for the terminal glyph. */
export function programBrand(program: string): CommandBrand | null {
  const normalized = normalizeProgramName(program);
  return BRANDS.get(normalized) ?? (isPythonName(normalized) ? 'python' : null);
}
