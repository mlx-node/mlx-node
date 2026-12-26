/**
 * Every title and body of a notice. The bodies are fixed words: at most the name of a site or a server goes in, never a
 * command, a path, an address, an email or text of the model. A lock screen shows them. A message of Personal is the one
 * exception: it is there to be read, and each device has a setting for its words.
 */

import { agentTitle } from '../chat/titles.js';
import type { Interaction, PermissionInteraction } from '../chat/types.js';
import { plainExcerpt } from '../github/excerpt.js';
import type { MessageKind } from '../personal/types.js';
import { NOTICE_BODY_MAX, NOTICE_TITLE_MAX, type NoticeKind } from './types.js';

/** The kinds that wait in a request card. */
export type RequestKind = Extract<
  NoticeKind,
  'permission' | 'question' | 'plan' | 'form' | 'web' | 'browser' | 'login'
>;

export interface RequestWords {
  kind: RequestKind;
  body: string;
}

const NAME_MAX = 60;

/** One line of at most `max` UTF-16 units, `…` included, never cut inside a character. */
function cut(text: string, max: number): string {
  if (text.length <= max) return text;
  let out = '';
  for (const ch of text) {
    if (out.length + ch.length > max - 1) break;
    out += ch;
  }
  return `${out.trimEnd()}…`;
}

function name(text: string | null): string | null {
  const line = agentTitle(text ?? '').trim();
  return line === '' ? null : cut(line, NAME_MAX);
}

/** The host of `https://github.com`; null when no URL parser reads it. */
function hostOf(origin: string): string | null {
  return URL.canParse(origin) ? name(new URL(origin).host) : null;
}

export function conversationTitle(title: string, mode: 'chat' | 'work'): string {
  const line = agentTitle(title).trim();
  if (line === '') return mode === 'chat' ? 'New chat' : 'New work';
  return cut(line, NOTICE_TITLE_MAX);
}

const PERMISSION_BODIES: Readonly<Record<PermissionInteraction['access'], string>> = {
  bash: 'Wants to run a command.',
  edit: 'Wants to change a file.',
  mcp: 'Wants to use a tool.',
  other: 'Wants to use a tool.',
};

export function requestWords(asked: Interaction): RequestWords {
  switch (asked.kind) {
    case 'permission':
      return { kind: 'permission', body: PERMISSION_BODIES[asked.access] };
    case 'question':
      return { kind: 'question', body: 'Has a question for you.' };
    case 'plan':
      return { kind: 'plan', body: 'The plan is ready for your review.' };
    case 'mcp-input':
      return { kind: 'form', body: `${name(asked.server) ?? 'A tool'} asks you for some details.` };
    case 'web':
      return {
        kind: 'web',
        body:
          asked.tool === 'search' ? 'Wants to search the web.' : `Wants to open ${name(asked.host) ?? 'a web page'}.`,
      };
    case 'browser':
      return { kind: 'browser', body: `Wants to use ${hostOf(asked.origin) ?? 'a web page'}.` };
    case 'login':
      return { kind: 'login', body: `Wants to sign in to ${name(asked.site) ?? 'a web page'}.` };
  }
}

export const DONE_IN_CHAT = 'The answer is ready.';
export const DONE_IN_WORK = 'The work is finished.';
export const MAIL_WAITS = 'An email draft waits for you.';
export const IMESSAGE_WAITS = 'An iMessage draft waits for you.';
export const GOAL_COMPLETE = 'The goal is complete.';
export const STUCK = 'Paused. Only you can go on with it.';
export const FAILED = 'Stopped because of a problem.';

export const IMAGES_TITLE = 'Images';

/** `saved` and `failed` are counts of one line of runs; at least one of them is not 0. */
export function picturesBody(saved: number, failed: number): string {
  const lost = failed === 1 ? 'A picture could not be made.' : `${failed} pictures could not be made.`;
  if (saved === 0) return lost;
  const ready = saved === 1 ? 'Your picture is ready.' : `Your ${saved} pictures are ready.`;
  return failed === 0 ? ready : `${ready} ${lost}`;
}

export const MODEL_READY = 'The model is ready to use.';
export const MODELS_READY = 'The models are ready to use.';
export const DOWNLOAD_FAILED = 'The download stopped because of a problem.';

export function downloadTitle(models: readonly string[]): string {
  return cut(models.join(' and '), NOTICE_TITLE_MAX);
}

export const PERSONAL_TITLE = 'Personal';

export interface TellWords {
  title: string;
  body: string;
  fixed: string;
}

function fixedTell(kind: MessageKind, needsPerson: boolean): string {
  if (kind === 'reminder') return 'A reminder is due';
  return needsPerson && kind !== 'problem' ? 'A question for you' : 'Something for you';
}

/** Escaped, the number at the start of a line stays: "5. December" is as often a date as a list. */
function withNumbers(text: string): string {
  return text.replace(/^(\s*\d{1,9})([.)])(?=\s)/gm, '$1\\$2');
}

/** `text` is Markdown. */
export function tellWords(message: {
  kind: MessageKind;
  title: string;
  text: string;
  needsPerson: boolean;
}): TellWords {
  const fixed = fixedTell(message.kind, message.needsPerson);
  const title = agentTitle(message.title).trim();
  const body = agentTitle(plainExcerpt(withNumbers(message.text), NOTICE_BODY_MAX) ?? '').trim();
  return {
    title: title === '' ? PERSONAL_TITLE : cut(title, NOTICE_TITLE_MAX),
    body: body === '' ? fixed : body,
    fixed,
  };
}

export function heldWords(count: number): TellWords {
  const fixed = count === 1 ? '1 new message' : `${count} new messages`;
  return { title: PERSONAL_TITLE, body: fixed, fixed };
}
