/**
 * The tool rows of Personal: which of its tools a call used, and what the first line of the result says happened. A
 * call reaches `mlx_personal` in two shapes, through `use_tool` or by its own name.
 */

import { type PersonalHead, readHead } from '../../../../src/chat/personal/result-text.js';
import { fill } from '../chat-strings';
import type { TranscriptEntry } from '../types';
import { PERSONAL } from './personal-strings';
import type { TimeWords } from './times';

export type { PersonalHead };
type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

const PREFIX = 'mlx_personal__';

export interface PersonalCall {
  /** `memory_search`, `reminder_set`, … */
  tool: string;
  input: Record<string, unknown>;
  /** Null while it runs, and for a result that is not of this tool. */
  head: PersonalHead | null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parsed(text: string | undefined): unknown {
  if (text === undefined) return undefined;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

/** A tool input: an object, or a JSON text of one the model wrote in its place. */
function fields(value: unknown): Record<string, unknown> {
  const input = typeof value === 'string' ? parsed(value) : value;
  return isRecord(input) ? input : {};
}

const cache = new WeakMap<ToolEntry, PersonalCall | null>();

function read(entry: ToolEntry): PersonalCall | null {
  const raw = fields(entry.input);
  const isWrapped = typeof raw.tool_name === 'string';
  const name = isWrapped ? (raw.tool_name as string) : entry.name;
  if (!name.startsWith(PREFIX) || (entry.name !== 'use_tool' && entry.name !== name)) return null;
  return {
    tool: name.slice(PREFIX.length),
    input: isWrapped ? fields(raw.tool_input) : raw,
    head: entry.output === undefined ? null : readHead(entry.output),
  };
}

/** Null when it is not a call of Personal's own tools. An entry never changes, so it is read once. */
export function personalCallOf(entry: ToolEntry): PersonalCall | null {
  if (entry.name !== 'use_tool' && !entry.name.startsWith(PREFIX)) return null;
  const known = cache.get(entry);
  if (known !== undefined) return known;
  const call = read(entry);
  cache.set(entry, call);
  return call;
}

/** What a row says. `moment` writes the local time of a result in words ({@link TimeWords.local}). */
export function personalCallWords(call: PersonalCall, moment: TimeWords['local']): string {
  const { head, tool } = call;
  const words = PERSONAL.tools;
  if (head === null) return Object.hasOwn(words.running, tool) ? words.running[tool]! : words.other;
  switch (head.kind) {
    case 'saved':
      return words.saved;
    case 'known':
      return words.known;
    case 'forgotten':
      return words.forgotten;
    case 'found':
      return head.notes + head.talks === 0 ? words.foundNothing : words.found;
    case 'reminder':
      return fill(words.reminder, { when: moment(head.at) });
    case 'task':
      return head.at === null ? words.taskNow : fill(words.taskLater, { when: moment(head.at) });
    case 'draft':
      return words.draft[head.job];
    case 'changed':
      return words.changed[head.job];
    case 'job-set':
      if (head.state === 'paused' && head.until !== null) {
        return fill(words.pausedUntil, { when: moment(head.until) });
      }
      return words.jobSet[head.state];
    case 'jobs':
      return words.jobs;
    case 'activity':
    case 'detail':
      return words.activity;
    case 'skill':
      return words.skill;
    case 'job-data':
      return words.jobData;
    case 'error':
      return head.code === 'no-web' ? words.noWeb : words.failed;
  }
}
