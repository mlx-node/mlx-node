/**
 * Folders a Work message attaches. The path comes from the page, so it is untrusted: its text must pass
 * {@link isFolderPathText} and the folder the Work folder rule. Only the real path reaches the agent, in a note; the app
 * never lists or reads the folder.
 */

import { type AttachFolderReply, type AttachmentInput, folderName, isFolderPathText } from './attachment-rule.js';
import { chatRouteError } from './route-errors.js';
import type { ChatMode } from './types.js';
import { checkWorkFolder, type WorkFolderRules } from './work-folder.js';

/** The folder at `path` as a message may attach it: its real path and name, or why not. */
export async function checkAttachFolder(path: string, rules: WorkFolderRules): Promise<AttachFolderReply> {
  if (!isFolderPathText(path)) return { ok: false, problem: 'bad-path' };
  const folder = await checkWorkFolder(path, rules);
  if (!folder.ok) return folder;
  // A link may lead to a path the note cannot carry.
  if (!isFolderPathText(folder.path)) return { ok: false, problem: 'bad-path' };
  return { ok: true, path: folder.path, name: folderName(folder.path) };
}

/**
 * The folders of a message about to go, checked again: Chat takes none; in Work each must still pass, its real path
 * must still be the path the page holds, and no real path may come twice. Any failure is `attachment-refused`.
 */
export async function assertSendFolders(
  mode: ChatMode,
  attachments: readonly AttachmentInput[],
  rules: WorkFolderRules,
): Promise<void> {
  const folders = attachments.flatMap((item) => (item.kind === 'folder' ? [item.path] : []));
  if (folders.length === 0) return;
  if (mode !== 'work') throw chatRouteError('attachment-refused');
  const seen = new Set<string>();
  for (const path of folders) {
    const check = await checkAttachFolder(path, rules);
    if (!check.ok || check.path !== path || seen.has(check.path)) throw chatRouteError('attachment-refused');
    seen.add(check.path);
  }
}
