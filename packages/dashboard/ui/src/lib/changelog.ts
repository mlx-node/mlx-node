/**
 * The changelog: one entry per version, newest first. The app's What's new dialog and the website's `/changelog` page
 * both read this file. A release sets its entry's `date`; until then the website hides it and the app shows it only
 * when the running version is that version.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'warm-start' | 'engine-control' | 'recommended-model';

export interface ChangelogHighlight {
  title: string;
  /** One or two short sentences. */
  text: string;
  demo?: DemoKey;
}

export interface ChangelogChange {
  type: ChangeType;
  text: string;
  pr?: number;
}

export interface ChangelogEntry {
  /** `X.Y.Z`. */
  version: string;
  /** Release day, `YYYY-MM-DD`; null until it is released. */
  date: string | null;
  highlights: ChangelogHighlight[];
  changes: ChangelogChange[];
}

export const CHANGE_TYPE_LABEL: Record<ChangeType, string> = { new: 'New', improved: 'Improved', fixed: 'Fixed' };

export const CHANGELOG: readonly ChangelogEntry[] = [
  {
    version: '0.0.29',
    date: null,
    highlights: [
      {
        title: 'Gmail in Chat and Work',
        text: 'Connect Gmail with a few clicks and ask what needs your reply. The model searches, reads and drafts. Only you can send.',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Connect Gmail from the Tools menu or Settings › Integrations. You sign in once in your browser, and nothing needs to be typed.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'The model searches and reads your mail, and each search and read shows in the conversation. It writes replies as drafts that you can edit.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'A draft is sent only when you click Send, and you have 5 seconds to undo it.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'Your mail goes only between your computer and Google. The sign-in is kept in the macOS Keychain, the Windows Credential Manager or the system keyring.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'After Chat reads your mail, it asks you before each web search, shows what it will send, and lets you always allow it.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'Connect up to 5 Gmail accounts. A search covers all of them, and each draft shows the account it is sent from.',
        pr: 487,
      },
      {
        type: 'new',
        text: 'Gmail settings now start with where your mail goes: between your computer and Google, never to a Portato server.',
        pr: 489,
      },
      {
        type: 'improved',
        text: 'Settings has a new Integrations tab for Gmail and GitHub. The GitHub sign-in moved there from Coding.',
        pr: 486,
      },
    ],
  },
  {
    version: '0.0.28',
    date: '2026-12-04',
    highlights: [
      {
        title: 'Faster first answer',
        text: 'Portato loads your model as soon as the window opens, so your first message no longer waits for it.',
        demo: 'warm-start',
      },
      {
        title: 'Start and stop the engine on the Engine page',
        text: 'The Engine page has a Start engine and a Stop engine button. The menu bar icon no longer has them.',
        demo: 'engine-control',
      },
      {
        title: 'Inkling-2-Mini is the recommended model',
        text: 'A new setup suggests Inkling-2-Mini first, and the model list shows it at the top.',
        demo: 'recommended-model',
      },
    ],
    changes: [
      {
        type: 'improved',
        text: 'Inkling-2-Mini prepares its GPU kernels while it loads, so its first answer starts sooner.',
        pr: 469,
      },
      {
        type: 'improved',
        text: 'Model caches are kept in ~/.cache/mlx-node. The app leaves the old ~/.mlx-node/cache folder as it is.',
        pr: 469,
      },
      {
        type: 'improved',
        text: 'The Chat item in the sidebar opens the conversation that is answering right now, if there is one.',
        pr: 469,
      },
      { type: 'improved', text: 'The Now strip on the Engine page shows Tokens generated and Disk cache.', pr: 469 },
      {
        type: 'new',
        text: 'This window: after an update, Portato shows what changed. Open it again from the command palette or Settings.',
        pr: 471,
      },
      {
        type: 'new',
        text: 'Portato tells you when an update is ready, in the sidebar and with a notification. Restart from there or from Settings.',
        pr: 475,
      },
      {
        type: 'new',
        text: 'Type /export-for-debug in a conversation, or use Export for debug… on the Sessions page, to save it as a zip for a bug report. Portato takes out keys and private data first, and you review the rest before you share it.',
        pr: 478,
      },
      {
        type: 'new',
        text: 'Ask Portato how to set it up or how to report a problem. Its built-in help answers in Chat and Work.',
        pr: 477,
      },
      {
        type: 'improved',
        text: 'The model knows it runs in Portato, which model it is, and where its weights are on your Mac.',
        pr: 477,
      },
      {
        type: 'improved',
        text: 'After you switch models in a conversation, the new model is told which model it is now.',
        pr: 479,
      },
      { type: 'improved', text: 'Work shows commands and diffs in color.', pr: 477 },
      {
        type: 'new',
        text: 'The Engine and Overview pages warn you when memory is tight or the cache cannot save.',
        pr: 470,
      },
      {
        type: 'fixed',
        text: 'When your Mac is short on memory, Inkling-2 still saves and restores a conversation instead of reading it all again.',
        pr: 470,
      },
      { type: 'fixed', text: 'Chat opens at the latest message when you come back to it from another page.', pr: 476 },
      {
        type: 'fixed',
        text: 'A message no longer fails after you pick a new model for a conversation that was closed.',
        pr: 479,
      },
    ],
  },
  {
    version: '0.0.27',
    date: '2026-12-01',
    highlights: [
      {
        title: 'Inkling-2-Mini is much faster',
        text: 'It writes answers faster and reads long prompts in far less time.',
      },
      {
        title: 'Colored code in Chat and Work',
        text: 'Code blocks in replies are colored for their language, in light and dark.',
      },
      {
        title: 'See what fills the context',
        text: 'The Context panel shows how much of the model’s context window a conversation uses, and what takes the room.',
      },
    ],
    changes: [
      { type: 'new', text: 'Qwen3 MoE models and quantized Qwen3 models run, also from GGUF files.', pr: 454 },
      {
        type: 'new',
        text: 'Pictures you sent show as thumbnails that open in a viewer, and you can copy them.',
        pr: 451,
      },
      { type: 'new', text: 'A Licenses tab in Settings lists the third-party software in the app.', pr: 452 },
      {
        type: 'improved',
        text: 'A new chat in the same folder reuses the saved start of earlier ones, so a long setup is not read again.',
        pr: 459,
      },
      {
        type: 'improved',
        text: 'On DGX Spark, Inkling-2-Mini and Qwen3.5 MoE read prompts much faster.',
        pr: 458,
      },
      {
        type: 'improved',
        text: 'Work runs a newer agent that keeps its token count right after Compact and Stop.',
        pr: 460,
      },
      {
        type: 'fixed',
        text: 'A new conversation stays in the list while its first answer waits for the model.',
        pr: 451,
      },
      {
        type: 'fixed',
        text: 'Opening a newer Portato while an older copy runs no longer quietly brings up the old one.',
        pr: 447,
      },
      { type: 'fixed', text: 'On Windows and Linux the title bar lines up with the sidebar.', pr: 447 },
    ],
  },
  {
    version: '0.0.26',
    date: '2026-11-29',
    highlights: [
      {
        title: 'Token activity on the Overview',
        text: 'See your tokens per day over the last year, with your peak day, longest turn and streaks.',
      },
      {
        title: 'One Settings page',
        text: 'Theme, model colors, fonts, the GitHub sign-in and your data folders are now in one place. Press ⌘, to open it.',
      },
      {
        title: 'Portato on DGX Spark',
        text: 'A Linux build for NVIDIA DGX Spark, installed as a .deb. The app tells you when a new version is out.',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Links to GitHub pull requests, issues and commits in a conversation show their title and state.',
        pr: 439,
      },
      { type: 'new', text: 'Commands the agent ran show the logo of the program, such as git, npm or cargo.', pr: 439 },
      { type: 'improved', text: 'Prompts are read faster on Apple Silicon, with a newer MLX.', pr: 442 },
    ],
  },
  {
    version: '0.0.25',
    date: '2026-11-29',
    highlights: [
      {
        title: 'A new model picker',
        text: 'Chat, Work and System One share one model menu: recommended models on top, the rest under More models.',
      },
      {
        title: 'Pictures in Work',
        text: 'Attach pictures to a Work message when the model can see images.',
      },
    ],
    changes: [
      { type: 'new', text: 'Hy4-flash and Qwen 3.8 Flash Next can read pictures.', pr: 435 },
      {
        type: 'new',
        text: 'On Windows with an NVIDIA GPU (preview), several chats run at once and earlier prompts are kept on the SSD.',
        pr: 434,
      },
      { type: 'improved', text: 'The conversation scrolls smoothly while an answer comes in.', pr: 433 },
      { type: 'fixed', text: 'The conversation list no longer jumps when you switch conversations.', pr: 433 },
      {
        type: 'fixed',
        text: 'The server stops a waiting model load when the app that asked for it goes away.',
        pr: 431,
      },
    ],
  },
  {
    version: '0.0.24',
    date: '2026-11-27',
    highlights: [
      {
        title: 'The first Portato release',
        text: 'A menu bar app for local models: Chat, Work in a folder, and the Control Panel to watch the engine.',
      },
    ],
    changes: [{ type: 'new', text: 'Downloads for Macs with Apple Silicon, and a preview for Windows on Arm.' }],
  },
];

/** The released entries, newest first: the website's list. */
export function releasedEntries(log: readonly ChangelogEntry[] = CHANGELOG): ChangelogEntry[] {
  return log.filter((entry) => entry.date !== null);
}

/** The host's answer: which versions the dialog shows (`app/whats-new`). */
export interface WhatsNewAnswer {
  current: string;
  show: boolean;
  /** Show the versions newer than this one, up to `current`; null: only `current`. */
  after: string | null;
}

/**
 * The entries the dialog shows, newest first: every version in (`after`, `current`] (only `current` when `after` is
 * null). An entry with no date counts only when it is the running version.
 */
export function unseenEntries(answer: WhatsNewAnswer, log: readonly ChangelogEntry[] = CHANGELOG): ChangelogEntry[] {
  return log.filter((entry) => {
    const toCurrent = compareAppVersions(entry.version, answer.current);
    if (toCurrent === null || toCurrent > 0) return false;
    if (entry.date === null && toCurrent !== 0) return false;
    if (answer.after === null) return toCurrent === 0;
    const toAfter = compareAppVersions(entry.version, answer.after);
    return toAfter !== null && toAfter > 0;
  });
}

/**
 * What the window shows when the user opens it by hand. An unseen range that was not shown yet is shown whole, because
 * closing the window marks every version in it seen.
 */
export function manualEntries(
  answer: WhatsNewAnswer,
  rangeShown: boolean,
  log: readonly ChangelogEntry[] = CHANGELOG,
): ChangelogEntry[] {
  const unseen = answer.show && !rangeShown ? unseenEntries(answer, log) : [];
  return unseen.length > 0 ? unseen : currentEntries(answer.current, log);
}

/**
 * What the window shows when the user opens it (palette, Settings): the running version's entry, else the newest
 * released entry older than it; none when the version is not `X.Y.Z`.
 */
export function currentEntries(current: string, log: readonly ChangelogEntry[] = CHANGELOG): ChangelogEntry[] {
  const same = log.find((entry) => compareAppVersions(entry.version, current) === 0);
  if (same !== undefined) return [same];
  const older = log.find((entry) => {
    const order = compareAppVersions(entry.version, current);
    return entry.date !== null && order !== null && order < 0;
  });
  return older === undefined ? [] : [older];
}
