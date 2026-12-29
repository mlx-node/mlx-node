/**
 * The app data folder of Chat and Work (`~/.mlx-node/chat`). Every file the app writes here is metadata or a fixed
 * text, except `web-ledger/`, which holds the web addresses of live Chat and Work sessions, `composer/<id>.json`, which holds
 * the messages the user queued (with their files) until they are sent, `never-allow.json`, which holds the words of
 * the commands the user never allows in a Work folder, `scratch-folders.json`, which holds the paths of the folders
 * Work without a folder made, `pdf-stage/` and `work-pdf/`, which hold the page images of the PDFs the PDF tool
 * reads, `upload-stage/`, which holds the files a paired phone is still sending, `gmail.json`, which holds the Gmail
 * account address, and `gmail-drafts/`, which holds the To line of each draft the user sent, with what was sent,
 * `onepassword.json`, which holds the names, UUIDs and sign-in addresses of the 1Password accounts Portato connects
 * to, and `password-book.json`, which holds the titles, usernames, vault titles and websites of the 1Password logins in
 * the Password book (never a value), and `personal/`, which holds the store of Personal beside the home of its agent
 * ({@link personalPaths}); any other chat text is written only by the agent, into its own home
 * `chat-agent/`. No Google token is ever written here: `gmail/` holds only the local
 * socket `mlx_gmail` asks, `logins/` only the one `mlx_logins` asks, and `github/` only the one `mlx_github` asks.
 */

import { randomUUID } from 'node:crypto';
import { mkdirSync, unlinkSync, writeFileSync } from 'node:fs';
import { chmod, mkdir, readdir, rename, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

import { mlxNodeHome } from '../paths.js';
import { renameSyncWithWinRetry } from './agent/address-ledger.js';
import {
  WORK_GUARD_WIN_COMMAND,
  WORK_GUARD_WIN_SCRIPT,
  WORK_WEB_GUARD_FLAG,
  WORK_WEB_GUARD_POSIX_COMMAND,
  WORK_WEB_GUARD_POSIX_SCRIPT,
  WORK_WEB_GUARD_WIN_COMMAND,
  WORK_WEB_GUARD_WIN_SCRIPT,
} from './agent/profiles.js';

export function defaultChatRoot(): string {
  return join(mlxNodeHome(), 'chat');
}

export interface ChatPaths {
  root: string;
  providers: string;
  conversations: string;
  modelWindows: string;
  /** The model of the last message that reached an agent (`last-model.ts`). */
  lastModel: string;
  /** `HOME` of the Chat agent: empty, never written by the app. */
  chatHome: string;
  /** cwd of the Chat agent process and of every Chat session: empty. */
  chatWorkspace: string;
  /** `GROK_HOME` of the Chat agent. */
  chatAgent: string;
  chatConfig: string;
  chatRequirements: string;
  chatSessions: string;
  plugins: string;
  /** The Work guard plugin folder (`workGuardManifest`), outside `plugins/` so a skill sync never removes it. */
  workGuard: string;
  /** cwd of the Work agent process: empty. Each Work session has its own cwd. */
  workProcess: string;
  /** `TMPDIR` of the Chat agent. */
  tmp: string;
  /** Work: the permission history files, one per conversation (metadata only; MCP lines name the server, never a value). */
  permissionLog: string;
  /** One address ledger file per session each host knows, read by that session's `mlx_web` server. */
  webLedger: string;
  /** One file per conversation with queued messages (`composer-store.ts`): the user's words, mode 0600. */
  composer: string;
  /** One file per conversation (`context-record.ts`): the agent's count at its last user turn's end, mode 0600. */
  context: string;
  /** Work: the "never allow" rules of each Work folder (`never-rules.ts`): command words the user chose, mode 0600. */
  neverAllow: string;
  /** Work: the app-wide Work settings (`work-settings.ts`). */
  workSettings: string;
  /** Work: the folders Work without a folder made (`work-scratch.ts`): real path, device and inode, mode 0600. */
  scratchFolders: string;
  /** The pages of PDFs for the PDF tool while the page sends them, one folder per stage (`pdf-store.ts`). */
  pdfStage: string;
  /** Work: the pages the PDF tool reads, one folder per PDF id with its `meta.json`. */
  workPdf: string;
  /** Work: the half files a paired phone sends (`upload-store.ts`). */
  uploadStage: string;
  /** Gmail: the account, its scopes and the two switches (`gmail-account/settings.ts`). */
  gmail: string;
  /** Gmail: the 0700 folder of the local socket `mlx_gmail` asks for reads (`gmail-account/broker.ts`); no token. */
  gmailBroker: string;
  /** Gmail: what became of the drafts of a conversation and its forks (`gmail-account/drafts.ts`), mode 0600. */
  gmailDrafts: string;
  /** GitHub: the switch for Personal (`github-account/settings.ts`), mode 0600. */
  github: string;
  /** GitHub: the 0700 folder of the local socket `mlx_github` asks (`github-account/broker.ts`); no token. */
  githubBroker: string;
  /** iMessage: switches and remote-control config (`imessage-account/settings.ts`), mode 0600. */
  imessage: string;
  /** iMessage: 0700 folder holding the local FTS5 mirror DB and broker socket folder. */
  imessageDir: string;
  /** iMessage: local SQLite FTS5 mirror of macOS `chat.db` + Contacts (`imessage-account/mirror.ts`). */
  imessageMirror: string;
  /** iMessage: private 0600 manifest tracking files staged into `~/Pictures/Portato/Outbox` (`imessage-account/media.ts`). */
  imessageOutboxManifest: string;
  /** iMessage: 0700 folder of the local socket `mlx_imessage` asks (`imessage-account/broker.ts`). */
  imessageBroker: string;
  /** iMessage: what became of the drafts of a conversation and its forks (`imessage-account/drafts.ts`), mode 0600. */
  imessageDrafts: string;
  /** iMessage: persisted conversation ids reserved for external remote-control replies, mode 0600. */
  imessageIsolated: string;
  /** The generated UI's view state of each conversation (`ui/store.ts`): values, sent marks, pass results, mode 0600. */
  uiState: string;
  /** The 0700 folder of the local socket `mlx_browser` asks for its calls (`browser-host/broker.ts`). */
  browserBroker: string;
  /** Sidecar JPEG screenshots for `use_tool` browser screenshot calls (`browser-shots.ts`), mode 0700/0600. */
  browserShots: string;
  /** 1Password: the accounts Portato connects to (`onepassword/accounts.ts`): names, UUIDs, addresses; no secret. */
  onePassword: string;
  /** 1Password: the Password book (`onepassword/book.ts`): item references, titles, usernames, websites; no value. */
  passwordBook: string;
  /** The 0700 folder of the local socket `mlx_logins` asks (`onepassword/login-broker.ts`); no value. */
  loginsBroker: string;
  /** User skills provenance registry (`user-skills/registry.ts`): source, commit sha, and file hashes, mode 0600. */
  skillsRegistry: string;
  /** Transaction journal for atomic skill install/update/remove crash recovery (`user-skills/journal.ts`), mode 0600. */
  skillsJournal: string;
  /** Temporary staged checkouts/folders while the user reviews a skill install plan (`user-skills/service.ts`), mode 0700. */
  skillsStage: string;
  /** Personal: its store, its settings and the folders of its agent ({@link personalPaths}). */
  personal: string;
}

export function chatPaths(root: string = defaultChatRoot()): ChatPaths {
  const chatAgent = join(root, 'chat-agent');
  return {
    root,
    providers: join(root, 'providers.json'),
    conversations: join(root, 'conversations.json'),
    modelWindows: join(root, 'model-windows.json'),
    lastModel: join(root, 'last-model.json'),
    chatHome: join(root, 'chat-home'),
    chatWorkspace: join(root, 'chat-workspace'),
    chatAgent,
    chatConfig: join(chatAgent, 'config.toml'),
    chatRequirements: join(chatAgent, 'requirements.toml'),
    chatSessions: join(chatAgent, 'sessions'),
    plugins: join(root, 'plugins'),
    workGuard: join(root, 'work-guard'),
    workProcess: join(root, 'work-process'),
    tmp: join(root, 'tmp'),
    permissionLog: join(root, 'permission'),
    webLedger: join(root, 'web-ledger'),
    composer: join(root, 'composer'),
    context: join(root, 'context'),
    neverAllow: join(root, 'never-allow.json'),
    workSettings: join(root, 'work-settings.json'),
    scratchFolders: join(root, 'scratch-folders.json'),
    pdfStage: join(root, 'pdf-stage'),
    workPdf: join(root, 'work-pdf'),
    uploadStage: join(root, 'upload-stage'),
    gmail: join(root, 'gmail.json'),
    gmailBroker: join(root, 'gmail'),
    gmailDrafts: join(root, 'gmail-drafts'),
    github: join(root, 'github.json'),
    githubBroker: join(root, 'github'),
    imessage: join(root, 'imessage.json'),
    imessageDir: join(root, 'imessage'),
    imessageMirror: join(root, 'imessage', 'mirror.sqlite'),
    imessageOutboxManifest: join(root, 'imessage', 'outbox-manifest.json'),
    imessageBroker: join(root, 'imessage', 'broker'),
    imessageDrafts: join(root, 'imessage-drafts'),
    imessageIsolated: join(root, 'imessage', 'isolated-conversations.json'),
    uiState: join(root, 'ui-state'),
    browserBroker: join(root, 'browser'),
    browserShots: join(root, 'browser-shots'),
    onePassword: join(root, 'onepassword.json'),
    passwordBook: join(root, 'password-book.json'),
    loginsBroker: join(root, 'logins'),
    skillsRegistry: join(root, 'skills-registry.json'),
    skillsJournal: join(root, 'skills-journal.json'),
    skillsStage: join(root, 'skills-stage'),
    personal: join(root, 'personal'),
  };
}

/**
 * The paths as the agent of Personal sees them: its own home, session folder, temp folder and address ledgers under
 * `personal/`, so nothing of it is in the home of Chat or of the user. Every other path stays.
 */
export function personalPaths(paths: ChatPaths): ChatPaths {
  const agent = join(paths.personal, 'agent');
  return {
    ...paths,
    chatHome: join(paths.personal, 'home'),
    chatWorkspace: join(paths.personal, 'workspace'),
    chatAgent: agent,
    chatConfig: join(agent, 'config.toml'),
    chatRequirements: join(agent, 'requirements.toml'),
    chatSessions: join(agent, 'sessions'),
    tmp: join(paths.personal, 'tmp'),
    webLedger: join(paths.personal, 'ledger'),
  };
}

/** The folders {@link personalPaths} adds: all the agent of Personal writes. The store's files stay. */
export function personalAgentDirs(paths: ChatPaths): string[] {
  const own = personalPaths(paths);
  return [own.chatAgent, own.chatHome, own.chatWorkspace, own.tmp, own.webLedger];
}

export function pluginDir(paths: ChatPaths, id: string): string {
  return join(paths.plugins, id);
}

/** Creates the app folders with mode 0700 (and repairs the mode of existing ones). */
export async function ensureChatDirs(paths: ChatPaths): Promise<void> {
  for (const dir of [
    paths.root,
    paths.chatHome,
    paths.chatWorkspace,
    paths.chatAgent,
    paths.chatSessions,
    paths.plugins,
    paths.tmp,
    paths.webLedger,
    paths.skillsStage,
  ]) {
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await chmod(dir, 0o700);
  }
}

/** Creates the Work agent's process folder and the `mlx_web` private ledger directory before every start. */
export async function ensureWorkProcessDir(paths: ChatPaths): Promise<void> {
  for (const dir of [paths.workProcess, paths.webLedger]) {
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await chmod(dir, 0o700);
  }
}

/**
 * Writes the Work guard plugin (`plugin.json`, `ask-web.sh` on POSIX, `ask.cmd` + `ask-web.cmd` on Windows) before
 * every Work agent start; a failure stops the start.
 */
export async function writeWorkGuard(
  paths: ChatPaths,
  manifest: string,
  platform: NodeJS.Platform = process.platform,
): Promise<void> {
  for (const dir of [paths.root, paths.workGuard]) {
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await chmod(dir, 0o700);
  }
  if (platform === 'win32') {
    await writeFileAtomic(join(paths.workGuard, WORK_GUARD_WIN_COMMAND), WORK_GUARD_WIN_SCRIPT);
    await writeFileAtomic(join(paths.workGuard, WORK_WEB_GUARD_WIN_COMMAND), WORK_WEB_GUARD_WIN_SCRIPT);
  } else {
    const webScript = join(paths.workGuard, WORK_WEB_GUARD_POSIX_COMMAND);
    await writeFileAtomic(webScript, WORK_WEB_GUARD_POSIX_SCRIPT, 0o700);
    await chmod(webScript, 0o700);
  }
  await writeFileAtomic(join(paths.workGuard, 'plugin.json'), manifest);
}

/**
 * Updates `<workGuard>/ask-web` synchronously with the session ids (and their subagents) whose `mlx_web` calls need
 * Gmail web consent right now, or removes it when none do. Matching per session keeps unrelated Work sessions silent
 * so user `PreToolUse` hooks keep working unimpeded.
 */
export function writeWorkWebGuardFlag(paths: ChatPaths, sessionIds: readonly string[]): void {
  const flag = join(paths.workGuard, WORK_WEB_GUARD_FLAG);
  const ids = [...new Set(sessionIds.filter((id) => id !== '' && !id.includes('\n') && !id.includes('\r')))];
  if (ids.length === 0) {
    try {
      unlinkSync(flag);
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code !== 'ENOENT' && code !== 'ENOTDIR') {
        // Best effort: ignore unlink failure.
      }
    }
    return;
  }
  const content = `${ids.flatMap((id) => [`"sessionId":${JSON.stringify(id)}`, `"session_id":${JSON.stringify(id)}`]).join('\n')}\n`;
  const temp = `${flag}.${randomUUID()}.tmp`;
  try {
    mkdirSync(paths.workGuard, { recursive: true, mode: 0o700 });
    writeFileSync(temp, content, { mode: 0o600, flag: 'wx' });
    renameSyncWithWinRetry(temp, flag);
  } catch {
    // Best effort: the host's permission decision and `mlx_web`'s fail-closed gate still enforce consent.
  } finally {
    try {
      unlinkSync(temp);
    } catch {
      // Renamed or never created.
    }
  }
}

/** Temp file and rename in the same folder, mode `mode` (default 0600). */
export async function writeFileAtomic(path: string, text: string, mode = 0o600): Promise<void> {
  const temp = `${path}.${randomUUID()}.tmp`;
  try {
    await writeFile(temp, text, { mode, flag: 'wx' });
    if (mode !== 0o600) await chmod(temp, mode);
    await rename(temp, path);
  } finally {
    await unlink(temp).catch(() => {});
  }
}

async function unlinkQuiet(path: string): Promise<void> {
  try {
    await unlink(path);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code !== 'ENOENT' && code !== 'ENOTDIR') throw error;
  }
}

/** The agent's full-text index of chat text, and its WAL files. */
export async function removeChatSearchIndex(paths: ChatPaths): Promise<void> {
  for (const suffix of ['', '-wal', '-shm'])
    await unlinkQuiet(join(paths.chatSessions, `session_search.sqlite${suffix}`));
}

/** Every `sessions/<cwd>/prompt_history.jsonl` of the Chat agent home: the agent keeps each typed prompt there. */
export async function removeChatPromptHistory(paths: ChatPaths): Promise<void> {
  let names: string[];
  try {
    names = await readdir(paths.chatSessions);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return;
    throw error;
  }
  for (const name of names) await unlinkQuiet(join(paths.chatSessions, name, 'prompt_history.jsonl'));
}

/**
 * Every file of `web-ledger/` whose name `keep` refuses: ledgers of sessions an earlier run knew, and temp files.
 * When `mode` is given, only files belonging to that mode are swept (`'work'` sweeps `'work-'` files; `'chat'` sweeps
 * non-`'work-'` files, covering both `'chat-'` and legacy bare `<uuid>.json` files), so the two hosts never delete
 * each other's live ledgers.
 */
export async function removeStaleLedgers(
  paths: ChatPaths,
  keep: (name: string) => boolean,
  mode?: 'chat' | 'work',
): Promise<void> {
  let names: string[];
  try {
    names = await readdir(paths.webLedger);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return;
    throw error;
  }
  for (const name of names) {
    if (mode === 'work' && !name.startsWith('work-')) continue;
    if (mode === 'chat' && name.startsWith('work-')) continue;
    if (!keep(name)) await unlinkQuiet(join(paths.webLedger, name));
  }
}
