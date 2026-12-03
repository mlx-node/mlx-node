/**
 * "Ask the model to check": the fixed instructions sent with the conversation's text, the text cut into parts that fit
 * the model's context window, and the reader of the answer's lines (`- <message number> | <kind> | <exact text>`). No
 * regular expressions.
 */

import type { AgentKind } from './detect.js';
import { EXTRA_MAX, EXTRA_TEXT_MAX } from './types.js';

export const CHECK_SYSTEM = [
  'You check a conversation for private data before a user shares it in a public bug report.',
  'Keys, tokens, passwords, emails, file paths and links are already replaced by placeholders such as [token_1] or ~. Skip them.',
  'List only what a person has to judge: names of people or customers, internal code names, private host names, and proprietary code.',
  'The user messages are headed "## Message <number>".',
  'Write one line per item and nothing else, in exactly this form:',
  '- <message number> | <kind> | <exact text>',
  'The kind is one of: name, codename, hostname, code.',
  'Copy the exact text as it appears in the conversation, on one line, at most 200 characters.',
  'If you find nothing, write exactly: - none',
].join('\n');

/** The user turn of one part: the part of the conversation, fenced. */
export function checkPrompt(part: string, index: number, count: number): string {
  const which = count > 1 ? ` (part ${index + 1} of ${count})` : '';
  return `Check this conversation${which}.\n\n<conversation>\n${part}\n</conversation>`;
}

/** The text in parts of at most `max` characters, cut at line ends where it can be; at most `parts` of them. */
export function checkParts(text: string, max: number, parts: number): { parts: string[]; checked: number } {
  const out: string[] = [];
  let at = 0;
  while (at < text.length && out.length < parts) {
    let end = Math.min(text.length, at + max);
    if (end < text.length) {
      const newline = text.lastIndexOf('\n', end);
      if (newline > at + max / 2) end = newline + 1;
    }
    out.push(text.slice(at, end));
    at = end;
  }
  return { parts: out, checked: text.length === 0 ? 1 : at / text.length };
}

export interface AgentCheckRow {
  message: number | null;
  kind: AgentKind;
  text: string;
}

function kindOf(word: string): AgentKind {
  const lower = word.trim().toLowerCase();
  let flat = '';
  for (const ch of lower) if (ch !== ' ' && ch !== '-' && ch !== '_') flat += ch;
  if (flat === 'name' || flat === 'person' || flat === 'customer' || flat === 'people') return 'name';
  if (flat === 'codename' || flat === 'project') return 'codename';
  if (flat === 'hostname' || flat === 'host' || flat === 'server') return 'hostname';
  if (flat === 'code' || flat === 'proprietarycode') return 'code';
  return 'other';
}

function messageOf(word: string): number | null {
  const text = word.trim();
  if (text === '' || text.length > 6) return null;
  let n = 0;
  for (let i = 0; i < text.length; i++) {
    const digit = text.charCodeAt(i) - 48;
    if (digit < 0 || digit > 9) return null;
    n = n * 10 + digit;
  }
  return n;
}

/** One pair of matching backticks or quotes around the whole text comes off. */
function unwrap(text: string): string {
  if (text.length < 2) return text;
  const first = text[0]!;
  const last = text[text.length - 1]!;
  if ((first === '`' || first === '"' || first === "'") && first === last) return text.slice(1, -1).trim();
  return text;
}

/** The rows of an answer: each `- n | kind | text` line, once per text; any other line is skipped. */
export function parseAgentCheck(answer: string): AgentCheckRow[] {
  const rows: AgentCheckRow[] = [];
  const seen = new Set<string>();
  for (const raw of answer.split('\n')) {
    const line = raw.trim();
    if (!line.startsWith('- ') && !line.startsWith('* ')) continue;
    const parts = line.slice(2).split('|');
    if (parts.length < 3) continue;
    const message = messageOf(parts[0]!);
    if (message === null) continue;
    const text = unwrap(parts.slice(2).join('|').trim());
    if (text.length < 2 || text.length > EXTRA_TEXT_MAX || seen.has(text)) continue;
    seen.add(text);
    rows.push({ message: message === 0 ? null : message, kind: kindOf(parts[1]!), text });
    if (rows.length >= EXTRA_MAX) break;
  }
  return rows;
}

/** The answer in the asked form: its rows, or null when it has neither a row nor the `- none` line. */
export function readCheckAnswer(answer: string): AgentCheckRow[] | null {
  const rows = parseAgentCheck(answer);
  if (rows.length > 0) return rows;
  for (const raw of answer.split('\n')) {
    const line = raw.trim().toLowerCase();
    if (line === '- none' || line === '* none' || line === 'none' || line === '- none.') return [];
  }
  return null;
}
