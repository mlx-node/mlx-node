/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'peek-links' | 'remote-pair' | 'remote-switch';

/** `D`: the demo keys it may name; the website's history names the demos it keeps. */
export interface ChangelogHighlight<D extends string = DemoKey> {
  title: string;
  /** One or two short sentences. */
  text: string;
  demo?: D;
}

export interface ChangelogChange {
  type: ChangeType;
  text: string;
  pr?: number;
}

export interface ChangelogEntry<D extends string = DemoKey> {
  /** `X.Y.Z`. */
  version: string;
  /** Release day, `YYYY-MM-DD`; null until it is released. */
  date: string | null;
  highlights: ChangelogHighlight<D>[];
  changes: ChangelogChange[];
}

export const CHANGE_TYPE_LABEL: Record<ChangeType, string> = { new: 'New', improved: 'Improved', fixed: 'Fixed' };

/** One entry: the newest version. */
export const CHANGELOG: readonly ChangelogEntry[] = [
  {
    version: '0.0.31',
    date: '2026-12-07',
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
        text: 'The Name in Settings › Remote is the name other Macs see, and a new Name reaches your paired Macs. A paired Mac on your network shows Nearby, and in Nearby Macs a Mac that uses this one shows Uses this Mac.',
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
];

/** The host's answer (`app/whats-new`). */
export interface WhatsNewAnswer {
  current: string;
  /** The window opens by itself. */
  show: boolean;
}

/** The running version's entry; null when the app has none for it (a dev build, a version that is not `X.Y.Z`). */
export function entryOf(current: string, log: readonly ChangelogEntry[] = CHANGELOG): ChangelogEntry | null {
  return log.find((entry) => compareAppVersions(entry.version, current) === 0) ?? null;
}
