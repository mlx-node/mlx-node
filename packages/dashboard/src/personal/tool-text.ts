/** Plain text for the results of `mlx_personal`: whole lines that fit, and the words around a match. */

import { RESULT_MAX_BYTES } from '../chat/personal/broker-wire.js';
import { oneLine } from './prompts.js';

const MORE = 'More was left out.';

/** The lines that fit into one result, whole ones only. */
export function fitLines(lines: readonly string[]): string {
  const out: string[] = [];
  let bytes = Buffer.byteLength(MORE) + 1;
  for (const line of lines) {
    bytes += Buffer.byteLength(line) + 1;
    if (bytes > RESULT_MAX_BYTES) return [...out, MORE].join('\n');
    out.push(line);
  }
  return out.join('\n');
}

/** One line of a text, cut around the first of the searched words when it is long. */
export function excerpt(text: string, query: string, max: number): string {
  const low = text.toLowerCase();
  const places = query
    .toLowerCase()
    .split(/\s+/)
    .filter((word) => word.length > 1)
    .map((word) => low.indexOf(word))
    .filter((at) => at > max / 2);
  if (text.length <= max || places.length === 0) return oneLine(text, max);
  const from = Math.min(...places) - Math.floor(max / 4);
  const space = text.indexOf(' ', from);
  let start = space === -1 || space > from + 40 ? from : space + 1;
  if (text.charCodeAt(start) >= 0xdc00 && text.charCodeAt(start) <= 0xdfff) start++;
  return `…${oneLine(text.slice(start), max - 1)}`;
}

/** The words in quotes, for a title or a sentence of the user. */
export function quoted(text: string, max = 200): string {
  return `"${oneLine(text, max)}"`;
}
