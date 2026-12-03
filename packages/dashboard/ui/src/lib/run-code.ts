/**
 * The syntax colors of a Work command row: its command in the shell's language, its output as a diff only when the
 * whole output is a unified diff (`git diff`, `diff -u`). Any other output stays plain text.
 */

import type { CodeLang } from './code-lang';
import { isWindowsPath } from './paths';

/** The agent's `FRONT_BACK_TRUNCATION_MARKER`: it joins the head and the tail of an output it cut. */
const CUT_MARKER = '\n\n... (output truncated) ...\n\n';

/** Header lines git writes between `diff --git` and `---`. A section can end here (a rename, a mode, a binary). */
const GIT_HEADERS: readonly string[] = [
  'index ',
  'old mode ',
  'new mode ',
  'deleted file mode ',
  'new file mode ',
  'similarity index ',
  'dissimilarity index ',
  'rename from ',
  'rename to ',
  'copy from ',
  'copy to ',
  'Binary files ',
];

/** The agent runs a command with PowerShell on Windows and with a POSIX shell elsewhere. */
export function commandLanguage(folder: string | null): CodeLang {
  return folder !== null && isWindowsPath(folder) ? 'powershell' : 'shell';
}

/** `'diff'` when the whole output is a unified diff, else undefined (plain text). */
export function outputLanguage(output: string): CodeLang | undefined {
  return isUnifiedDiff(output) ? 'diff' : undefined;
}

function linesOf(text: string): string[] {
  const lines = text.split('\n');
  if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
  return lines.map((line) => (line.endsWith('\r') ? line.slice(0, -1) : line));
}

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

/** `-12,3` or `+4` from `at`: the count (1 when omitted) and where it ends, or null. */
function rangeAt(line: string, at: number, sign: string): { count: number; end: number } | null {
  if (line[at] !== sign) return null;
  let i = at + 1;
  const start = i;
  while (i < line.length && isDigit(line.charCodeAt(i))) i += 1;
  if (i === start) return null;
  if (line[i] !== ',') return { count: 1, end: i };
  i += 1;
  const from = i;
  while (i < line.length && isDigit(line.charCodeAt(i))) i += 1;
  if (i === from || i - from > 9) return null;
  return { count: Number(line.slice(from, i)), end: i };
}

/** `@@ -a[,b] +c[,d] @@…`: the old and new line counts, or null. */
function hunkHeader(line: string): { old: number; new: number } | null {
  if (!line.startsWith('@@ ')) return null;
  const old = rangeAt(line, 3, '-');
  if (old === null || line[old.end] !== ' ') return null;
  const added = rangeAt(line, old.end + 1, '+');
  if (added === null || !line.startsWith(' @@', added.end)) return null;
  return { old: old.count, new: added.count };
}

/**
 * Reads file sections from `lines[at]` on. `open`: the text was cut after these lines, so the last hunk may end early.
 * Returns the hunks read, or -1 when a line does not belong to a unified diff.
 */
function readSections(lines: readonly string[], at: number, open: boolean): number {
  let hunks = 0;
  let i = at;
  while (i < lines.length) {
    const line = lines[i]!;
    if (line.startsWith('diff ')) {
      i += 1;
      while (i < lines.length && GIT_HEADERS.some((head) => lines[i]!.startsWith(head))) i += 1;
      continue;
    }
    if (line.startsWith('--- ')) {
      if (i + 1 === lines.length) return open ? hunks : -1;
      if (!lines[i + 1]!.startsWith('+++ ')) return -1;
      i += 2;
      if (i === lines.length) return open ? hunks : -1;
      if (!lines[i]!.startsWith('@@ ')) return -1;
      continue;
    }
    const head = hunkHeader(line);
    if (head === null) return -1;
    hunks += 1;
    i += 1;
    let old = head.old;
    let added = head.new;
    while (i < lines.length && (old > 0 || added > 0)) {
      const body = lines[i]!;
      const mark = body[0];
      if (mark === undefined || mark === ' ') {
        old -= 1;
        added -= 1;
      } else if (mark === '-') old -= 1;
      else if (mark === '+') added -= 1;
      else if (mark !== '\\') return -1;
      if (old < 0 || added < 0) return -1;
      i += 1;
    }
    if (old > 0 || added > 0) return open ? hunks : -1;
    while (i < lines.length && lines[i]!.startsWith('\\')) i += 1;
  }
  return hunks;
}

/** A tail that starts mid-hunk: body lines until the first section or hunk header, then whole sections. */
function readTail(lines: readonly string[]): boolean {
  for (let i = 1; i < lines.length; i += 1) {
    const line = lines[i]!;
    if (line.startsWith('diff ') || line.startsWith('@@ ')) return readSections(lines, i, true) >= 0;
    const mark = line[0];
    if (mark !== undefined && mark !== ' ' && mark !== '-' && mark !== '+' && mark !== '\\') return false;
  }
  return true;
}

/**
 * True when the text is one or more unified diff file sections: `diff …` with git's header lines, or `--- ` and
 * `+++ ` lines, each followed by `@@` hunks whose line counts match their bodies. A cut by the agent (its marker) or
 * by the host's field cap may end a hunk early; the agent's tail starts mid-line, so its first line is not read.
 */
export function isUnifiedDiff(text: string): boolean {
  const first = text.charCodeAt(0);
  if (first !== 0x64 && first !== 0x2d) return false;
  const cut = text.indexOf(CUT_MARKER);
  if (cut === -1) return readSections(linesOf(text), 0, true) > 0;
  if (readSections(linesOf(text.slice(0, cut)), 0, true) <= 0) return false;
  return readTail(linesOf(text.slice(cut + CUT_MARKER.length)));
}
