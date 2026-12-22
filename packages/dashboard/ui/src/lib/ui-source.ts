/**
 * The answer text without its view fences, for Copy: the host's rules for which fences count (docs/intelligent-ui.md
 * 4.1), as the phone reads them (`UiSource.strip`).
 */

import { fenceWord } from './code-lang';
import { visibleText } from './link-rule';

/** The host builds views from at most this many fences of one answer. */
const MAX_FENCES = 16;

interface Opener {
  indent: number;
  mark: number;
  count: number;
  info: string;
}

function indentOf(line: string): number {
  let at = 0;
  while (at < line.length && line.charCodeAt(at) === 0x20) at += 1;
  return at;
}

/** A fence opener: up to 3 spaces, 3 or more backticks or tildes, and a backtick fence's info has no backtick. */
function openerOf(line: string): Opener | null {
  const indent = indentOf(line);
  if (indent > 3 || indent >= line.length) return null;
  const mark = line.charCodeAt(indent);
  if (mark !== 0x60 && mark !== 0x7e) return null;
  let end = indent;
  while (end < line.length && line.charCodeAt(end) === mark) end += 1;
  const count = end - indent;
  const info = line.slice(end);
  if (count < 3 || (mark === 0x60 && info.includes('`'))) return null;
  return { indent, mark, count, info };
}

/** A closer of a fence opened with `count` of `mark`: up to 3 spaces, as many marks or more, then only blanks. */
function isCloser(line: string, mark: number, count: number): boolean {
  const indent = indentOf(line);
  if (indent > 3) return false;
  let end = indent;
  while (end < line.length && line.charCodeAt(end) === mark) end += 1;
  if (end - indent < count) return false;
  for (let at = end; at < line.length; at += 1) {
    const code = line.charCodeAt(at);
    if (code !== 0x20 && code !== 0x09 && code !== 0x0d) return false;
  }
  return true;
}

function isView(info: string): boolean {
  const word = fenceWord(info);
  return word === 'ui' || word === 'ui-request';
}

function isBlank(line: string): boolean {
  return line.trim() === '';
}

/** The text without its `ui` and `ui-request` fences that open at column 0; the blank lines around one become one. */
export function stripUiSource(text: string): string {
  const segments: string[][] = [[]];
  let open: { mark: number; count: number; view: boolean } | null = null;
  let found = 0;
  for (const line of text.split('\n')) {
    const plain = visibleText(line);
    if (open === null) {
      const opener = openerOf(plain);
      if (opener === null) {
        segments[segments.length - 1]!.push(line);
        continue;
      }
      // Only an opener at column 0 makes a view; an indented one is a code block like any other.
      const view = found < MAX_FENCES && opener.indent === 0 && isView(opener.info);
      open = { mark: opener.mark, count: opener.count, view };
      if (view) {
        found += 1;
        segments.push([]);
      } else {
        segments[segments.length - 1]!.push(line);
      }
      continue;
    }
    const closes = isCloser(plain, open.mark, open.count);
    if (!open.view) segments[segments.length - 1]!.push(line);
    if (closes) open = null;
  }
  if (segments.length === 1) return text;
  const last = segments.length - 1;
  const parts: string[] = [];
  segments.forEach((lines, index) => {
    let from = 0;
    let to = lines.length;
    if (index > 0) while (from < to && isBlank(lines[from]!)) from += 1;
    if (index < last) while (to > from && isBlank(lines[to - 1]!)) to -= 1;
    if (to > from) parts.push(lines.slice(from, to).join('\n'));
  });
  return parts.join('\n\n');
}
