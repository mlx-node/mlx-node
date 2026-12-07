/**
 * The changelog: one entry per version, newest first. The app's What's new dialog and the website's `/changelog` page
 * both read this file. A release sets its entry's `date`; until then the website hides it and the app shows it only
 * when the running version is that version.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey =
  | 'warm-start'
  | 'engine-control'
  | 'recommended-model'
  | 'web-search-duckduckgo'
  | 'gmail-route'
  | 'qwen4-model'
  | 'peek-links'
  | 'peek-dev-server'
  | 'code-preview'
  | 'remote-pair'
  | 'remote-switch';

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
    version: '0.0.31',
    date: null,
    highlights: [
      {
        title: 'Pair your Macs',
        text: 'Turn on sharing on one Mac. Click Pair on another Mac, approve the request on the first, then type the PIN it shows.',
        demo: 'remote-pair',
      },
      {
        title: 'Run on your bigger Mac',
        text: 'Pick a paired Mac in the title bar. Chat and Work on this Mac use its engine, or you control its whole Portato.',
        demo: 'remote-switch',
      },
      {
        title: 'Pages open beside the chat',
        text: 'Links, pull requests and code previews open in Peek, a side pane with tabs. You can keep chatting while the page stays in view.',
        demo: 'peek-links',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Settings › Remote shares this Mac in one of two modes. Inference only lets paired Macs use its engine; Full control also lets them use its Chat, Work and Control Panel.',
        pr: 505,
      },
      {
        type: 'new',
        text: 'Click Pair on a Mac found on your network, then approve the request on that Mac. You can also pair by address, for example over Tailscale, or with a pairing code, and use the engine of an mlx serve server.',
        pr: 505,
      },
      {
        type: 'new',
        text: 'Pairing and every connection after it use TLS 1.3 with a post-quantum key exchange (X25519MLKEM768). Pairing sends a proof of the PIN, not the PIN. A PIN works once within 2 minutes, and you can revoke a paired Mac at any time.',
        pr: 505,
      },
      {
        type: 'improved',
        text: "With another Mac's engine, the Engine and Overview pages show its live speed, turns and history, and Work still edits files on this Mac.",
        pr: 505,
      },
      {
        type: 'new',
        text: 'The Name in Settings › Remote is the name other Macs see. In Saved hosts, a Mac on your network shows Nearby; in Nearby Macs, a Mac that uses this one shows Uses this Mac.',
        pr: 515,
      },
      {
        type: 'new',
        text: 'Hover a link to peek at it, open it in your browser or copy it. Settings › Appearance › Links sets what a plain click does; Shift-click always peeks, and Cmd-click (Ctrl-click on Windows and Linux) always opens your browser.',
        pr: 502,
      },
      {
        type: 'new',
        text: 'When the agent starts a dev server in Work, click the localhost chip on its command to open the page in Peek. Ask for a change and watch the page update.',
        pr: 502,
      },
      {
        type: 'new',
        text: 'Finished HTML and SVG code blocks get a Preview button that opens the page in Peek. The page runs in its own sandbox, with no access to the app or your sign-ins.',
        pr: 502,
      },
      {
        type: 'new',
        text: 'Peek keeps up to 6 tabs, and each page stays alive while you read another. Option-Cmd-B (Ctrl+Alt+B on Windows and Linux) shows or hides the pane, and you can drag its edge to resize it.',
        pr: 502,
      },
      {
        type: 'new',
        text: 'Type an address such as localhost:3000 in Peek to open a server on this computer. Server and preview tabs have developer tools.',
        pr: 502,
      },
      {
        type: 'improved',
        text: 'Web pages, local servers and previews each run in their own session, which refuses permissions and downloads. Links that leave a page open in your browser.',
        pr: 502,
      },
      {
        type: 'improved',
        text: 'In Chat, tool calls sit in the thread without boxes, and web rows show the logo of the search provider that answered. A group of calls shows its total time and folds when it ends, unless a call failed or waits for you.',
        pr: 509,
      },
      {
        type: 'improved',
        text: 'An answer in Chat looks the same while it streams as when it is done, and long answers draw faster.',
        pr: 509,
      },
      {
        type: 'improved',
        text: "On the Sessions page, a session's turn timeline colors each step by kind and plays back smoothly.",
        pr: 509,
      },
      {
        type: 'fixed',
        text: 'A tool call no longer fails when the model puts quotes around a one-word value, such as a tool name.',
        pr: 509,
      },
      {
        type: 'improved',
        text: 'On Macs with 36 GB of memory or less, Qwen4-35B-A3B can now use up to 256K tokens of context. The part that does not fit in memory stays on the SSD.',
        pr: 517,
      },
      {
        type: 'improved',
        text: 'On Macs with 36 GB of memory, Qwen4-35B-A3B now keeps the whole model in memory and turns on fast speculative answers. On M3 and M4 Macs, it also reads prompts much faster.',
        pr: 508,
      },
      {
        type: 'improved',
        text: 'In a long agent session on an M5 Max, Qwen4-35B-A3B reads new input 70% faster and answers 48% faster than in 0.0.30.',
        pr: 511,
      },
      {
        type: 'improved',
        text: 'On an M5 Max, Qwen4-35B-A3B answers up to 61% faster in total when 2 to 4 chats run at once.',
        pr: 501,
      },
      {
        type: 'improved',
        text: 'When you add the first picture to a long Qwen4-35B-A3B chat, it no longer reads the whole chat again, and answers after a picture come faster.',
        pr: 511,
      },
      {
        type: 'improved',
        text: 'In Chat and Work, a Qwen4-35B-A3B or Qwen 3.8 Flash Next conversation can now hold up to 64 pictures instead of 4.',
        pr: 504,
      },
      {
        type: 'new',
        text: 'Qwen4-35B-A3B now runs on Windows and Linux with an NVIDIA GPU that has 32 GB of memory or more. On DGX Spark and RTX Spark, it uses the NVFP4 build by default.',
        pr: 500,
      },
      {
        type: 'improved',
        text: 'On DGX Spark and RTX Spark, mlx serve and mlx tts turn speech into text and text into speech faster, and Qwen3-ASR can load Q8_0 GGUF files.',
        pr: 513,
      },
      {
        type: 'fixed',
        text: 'On Windows with an NVIDIA GPU, the first message after you install Portato no longer fails.',
        pr: 503,
      },
      { type: 'improved', text: 'On Windows, Portato now installs about 2,360 files instead of 7,682.', pr: 499 },
    ],
  },
  {
    version: '0.0.30',
    date: '2026-12-06',
    highlights: [
      {
        title: 'Web search with no API key',
        text: 'Choose DuckDuckGo on the Web Search page with Crawler off to search the web and read approved pages directly in Chat and Work. No account or API key needed.',
        demo: 'web-search-duckduckgo',
      },
      {
        title: 'Gmail in Chat and Work',
        text: 'Connect up to 5 Gmail accounts and ask what needs your reply. Gmail connects directly to Google with no Portato server, and only you can send.',
        demo: 'gmail-route',
      },
      {
        title: 'Qwen4-35B-A3B on Apple Silicon',
        text: 'Qwen4-35B-A3B is the new recommended default on Apple Silicon Macs with at least 32 GB of memory. It brings vision, up to 1M context depending on available memory, and fast speculative answers.',
        demo: 'qwen4-model',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'On Apple Silicon Macs with 64 GB or more of memory, Qwen4-35B-A3B defaults to the higher-precision UD-Q6_K build (51.9 GB), while UD-Q4_K_XL (47.4 GB) remains available for Macs with at least 32 GB; both stream Q8_0 Engram weights from SSD, and Inkling-2-Mini stays the default on Macs under 32 GB, Windows, and Linux.',
        pr: 495,
      },
      {
        type: 'improved',
        text: 'Default sampling settings now match official model-card presets across Qwen4, Qwen3.5/3.6/3.8, Qwen3, and Gemma 4 (including thinking and non-thinking modes where supported), and follow per-model defaults from generation_config.json and GGUF metadata unless overridden.',
        pr: 495,
      },
      {
        type: 'improved',
        text: 'Metal decode and speculative-drafting optimizations keep the draft head active on longer contexts and reduce GPU sync waits for faster Qwen4-35B-A3B replies, especially across concurrent chats.',
        pr: 495,
      },
      {
        type: 'improved',
        text: 'Portato now opens straight into the workspace while scanning your models folder in the background, showing placeholders in Overview Health and a Scanning models status on the Models page.',
        pr: 494,
      },
      {
        type: 'improved',
        text: 'The Sessions page now fills in prefill stats from saved SQLite trace records when a session log does not include prefill counts.',
        pr: 494,
      },
      {
        type: 'new',
        text: 'Connect Gmail from the Tools menu or Settings › Integrations, where GitHub sign-in also moved from Coding.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'Your Gmail sign-in stays in the macOS Keychain, Windows Credential Manager or system keyring, and by default Chat asks before searching the web after reading mail.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'Sending a Gmail draft waits 5 seconds with an Undo button, and each draft shows which account it sends from.',
        pr: 487,
      },
      {
        type: 'new',
        text: 'Gmail settings open with a route view showing the Gmail connection goes straight to Google with no Portato server, alongside the Work access note.',
        pr: 489,
      },
      {
        type: 'improved',
        text: 'Your chosen search provider and separate Firecrawl Crawler toggle on the Web Search page keep working as before; select DuckDuckGo with Crawler off for direct page reads in Chat and Work.',
        pr: 490,
      },
      {
        type: 'new',
        text: 'Set the default permission mode for new Work conversations in Settings › Coding › Work.',
        pr: 484,
      },
      {
        type: 'improved',
        text: 'Portato no longer preloads a model when the window opens, so memory stays free until you send a message.',
        pr: 485,
      },
      {
        type: 'improved',
        text: 'Chat uses a 48% smaller system prompt, and PDF pages are marked as data in Chat and Work.',
        pr: 483,
      },
      {
        type: 'improved',
        text: 'Qwen 3.8 Flash Next and Inkling-2-Mini load and answer faster on NVIDIA GPUs and Windows ARM64, with faster disk cache reuse.',
        pr: 474,
      },
      {
        type: 'fixed',
        text: 'Qwen4 follow-up turns with cached images in memory now run alongside other chats, and the Engine and Overview pages show waiting for active turns instead of no free lane during exclusive turns.',
        pr: 491,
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
