/**
 * Folders and files a Work message attaches by their path. The path comes from the page, so it is untrusted: its text
 * must pass {@link isFolderPathText}, a folder the Work folder rule and a file {@link checkWorkFile}. Only the real path
 * reaches the agent, in a note; the app never lists the folder or reads the file.
 */

import {
  type AttachFileReply,
  type AttachFolderReply,
  type AttachmentInput,
  folderName,
  isFolderPathText,
} from './attachment-rule.js';
import { chatRouteError } from './route-errors.js';
import type { ChatMode } from './types.js';
import { checkWorkFile, checkWorkFolder, type WorkFolderRules } from './work-folder.js';

/** The folder at `path` as a message may attach it: its real path and name, or why not. */
export async function checkAttachFolder(path: string, rules: WorkFolderRules): Promise<AttachFolderReply> {
  if (!isFolderPathText(path)) return { ok: false, problem: 'bad-path' };
  const folder = await checkWorkFolder(path, rules);
  if (!folder.ok) return folder;
  // A link may lead to a path the note cannot carry.
  if (!isFolderPathText(folder.path)) return { ok: false, problem: 'bad-path' };
  return { ok: true, path: folder.path, name: folderName(folder.path) };
}

/** The file at `path` as a message may name it: its real path, name and size, or why not. */
export async function checkAttachFile(path: string, rules: WorkFolderRules): Promise<AttachFileReply> {
  if (!isFolderPathText(path)) return { ok: false, problem: 'bad-path' };
  const file = await checkWorkFile(path, rules);
  if (!file.ok) return file;
  if (!isFolderPathText(file.path)) return { ok: false, problem: 'bad-path' };
  return { ok: true, path: file.path, name: folderName(file.path), bytes: file.bytes };
}

/**
 * The folders and the files sent by their path of a message about to go, checked again: Chat takes none; in Work each
 * must still pass, its real path must still be the path the page holds, and no folder may come twice. Any failure is
 * `attachment-refused`.
 */
export async function assertSendPaths(
  mode: ChatMode,
  attachments: readonly AttachmentInput[],
  rules: WorkFolderRules,
): Promise<void> {
  const folders = attachments.flatMap((item) => (item.kind === 'folder' ? [item.path] : []));
  const files = attachments.flatMap((item) => (item.kind === 'path' ? [item.path] : []));
  if (folders.length + files.length === 0) return;
  if (mode !== 'work') throw chatRouteError('attachment-refused');
  const seen = new Set<string>();
  for (const path of folders) {
    const check = await checkAttachFolder(path, rules);
    if (!check.ok || check.path !== path || seen.has(check.path)) throw chatRouteError('attachment-refused');
    seen.add(check.path);
  }
  for (const path of files) {
    const check = await checkAttachFile(path, rules);
    if (!check.ok || check.path !== path) throw chatRouteError('attachment-refused');
  }
}
