/**
 * A folder a Work message attaches: the page holds its path only, from the native dialog, and the host checks it
 * (`GET /chat/work/attach-folder`) before its chip is ready. Nothing in the folder is listed or read.
 */

import {
  ATTACH_MAX,
  type AttachFolderProblem,
  type AttachFolderReply,
  folderName,
  safeName,
} from '../../../src/chat/attachment-rule.js';
import { getJson } from './api';
import { type AttachTarget, noteName } from './chat-attachments';
import { CHAT, fill } from './chat-strings';
import type { ChatMode } from './chat-types';
import { nextDraftId } from './system-one';

const PROBLEMS: Readonly<Record<AttachFolderProblem, string>> = CHAT.attach.errors.folderProblems;

export function checkFolder(path: string): Promise<AttachFolderReply> {
  return getJson<AttachFolderReply>(`/chat/work/attach-folder?path=${encodeURIComponent(path)}`);
}

/** The sentence for a folder the host refused. */
export function folderProblemText(problem: AttachFolderProblem, name: string): string {
  return fill(PROBLEMS[problem], { name: noteName(name) });
}

/** The sentence for a folder dropped or pasted on the composer, which is never read. */
export function droppedFolderText(name: string, mode: ChatMode): string {
  const e = CHAT.attach.errors;
  return fill(mode === 'work' ? e.folderUseRow : e.folderChat, { name: noteName(safeName(name)) });
}

/**
 * Adds the folder at `path`: its chip shows at once while the host checks it, then holds the real path the host
 * answers. A chip removed during the check stays removed. Answers the sentence of a refusal, or null.
 */
export async function addFolderDraft(
  path: string,
  target: AttachTarget,
  check: (path: string) => Promise<AttachFolderReply> = checkFolder,
): Promise<string | null> {
  const e = CHAT.attach.errors;
  const name = folderName(path);
  const held = target.read();
  if (held.length >= ATTACH_MAX) return fill(e.tooMany, { n: 1 });
  if (held.some((item) => item.kind === 'folder' && item.path === path)) {
    return fill(e.folderTwice, { name: noteName(name) });
  }
  const id = nextDraftId('folder');
  target.write([...held, { id, kind: 'folder', name, path, checking: true }]);
  let reply: AttachFolderReply | null;
  try {
    reply = await check(path);
  } catch {
    reply = null;
  }
  const now = target.read();
  if (!now.some((item) => item.id === id)) return null;
  const others = now.filter((item) => item.id !== id);
  if (reply === null) {
    target.write(others);
    return fill(e.folderCheckFailed, { name: noteName(name) });
  }
  if (!reply.ok) {
    target.write(others);
    return folderProblemText(reply.problem, name);
  }
  const { path: real, name: shown } = reply;
  if (others.some((item) => item.kind === 'folder' && item.path === real)) {
    target.write(others);
    return fill(e.folderTwice, { name: noteName(shown) });
  }
  target.write(
    now.map((item) => (item.id === id ? { id, kind: 'folder', name: shown, path: real, checking: false } : item)),
  );
  return null;
}
