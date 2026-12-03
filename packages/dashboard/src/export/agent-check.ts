/**
 * "Ask the agent to check": the one fixed review turn the sheet sends to the conversation, and the parser of the
 * answer's lines (`- <message number> | <kind> | <exact text>`) into extra review rows. Read by the page. No regular
 * expressions.
 */

import type { AgentKind } from './detect.js';
import { EXTRA_MAX, EXTRA_TEXT_MAX } from './types.js';

export const AGENT_CHECK_PROMPT = [
  'I want to share this conversation in a bug report. Please check it for private data first. Do not run any tools.',
  'List only what a person has to judge: names of people or customers, internal code names, private host names, and proprietary code.',
  'Skip keys, tokens, passwords, emails, file paths and links. The app finds those itself.',
  'Number my messages from 1 in the order I sent them.',
  'Write one line per item and nothing else, in exactly this form:',
  '- <message number> | <kind> | <exact text>',
  'The kind is one of: name, codename, hostname, code.',
  'Copy the exact text as it appears in the conversation, on one line, at most 200 characters.',
  'If you find nothing, write exactly: - none',
].join('\n');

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

/** The rows of the agent's answer: each `- n | kind | text` line, once per text; any other line is skipped. */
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
