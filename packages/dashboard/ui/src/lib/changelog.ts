/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'work-skills' | 'system-one-source' | 'clef-decide';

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
    version: '0.0.34',
    date: '2026-12-14',
    highlights: [
      {
        title: 'Add skills to Work',
        text: 'In Settings › Coding, install skills from a GitHub repository, a folder or a plugin marketplace, for all your projects or just one, and use them as slash commands in Work. Before anything is installed, you see each skill and its files, and whether it comes with scripts.',
        demo: 'work-skills',
      },
      {
        title: 'System One shows what it reads',
        text: 'While a run reads your text, images or PDF pages, System One shows them beside the answers, and in Extract you can select a field to see the words it came from. A run and its answers are still there when you leave the page and come back.',
        demo: 'system-one-source',
      },
      {
        title: 'Clef-2 decides with images',
        text: 'Decide in System One can now use Clef-2, which reads up to four images along with your case. You can download it on the Models page or from Get models in System One.',
        demo: 'clef-decide',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Settings › Appearance has a Status icon switch that hides Portato from the menu bar on Mac, or from the system tray on Windows and Linux, where closing the window then quits it.',
        pr: 541,
      },
      {
        type: 'new',
        text: 'Cmd+W (Ctrl+W on Windows and Linux) closes the window, or the Peek tab when Peek has focus.',
        pr: 541,
      },
      {
        type: 'new',
        text: 'In Chat and Work, Tab moves to the message box when no button or field has focus.',
        pr: 541,
      },
      {
        type: 'new',
        text: 'Type /perf-metrics in a Chat or Work conversation to record its speed details, so Export for debug shows where the time went.',
        pr: 558,
      },
      {
        type: 'new',
        text: "The Command Palette can open or close a Peek tab, show the agent's tab, take it over or hand it back, and stop the agent's browsing.",
        pr: 557,
      },
      {
        type: 'new',
        text: 'On RTX Spark and DGX Spark, the Models page offers Clef-2 as an NVFP4-MXFP8 build, which loads in about 5 seconds on RTX Spark.',
        pr: 555,
      },
      {
        type: 'improved',
        text: 'When you switch a Chat or Work conversation to a model of another family, the thread says it is compacted for the new model, and why.',
        pr: 559,
      },
      {
        type: 'improved',
        text: 'In Peek, your matching 1Password logins and one-time codes show right under the field you click into, and picking one opens the approval sheet.',
        pr: 551,
      },
      {
        type: 'improved',
        text: "In Chat and Work, the agent's page screenshots are kept with the conversation, so they still show after you open it again.",
        pr: 557,
      },
      {
        type: 'improved',
        text: 'Chat bubbles no longer show a time tooltip when you hover over them.',
        pr: 541,
      },
      {
        type: 'improved',
        text: 'On RTX Spark and DGX Spark, the recommended Qwen4-35B-A3B download on the Models page is now the NVFP4-MXFP8 build.',
        pr: 544,
      },
      {
        type: 'improved',
        text: 'On a Mac, System One now offers Clairic Flash, Clairic and Clef-2 only as UD-Q6_K builds, and Clef-2 needs 64 GB of memory.',
        pr: 561,
      },
      {
        type: 'improved',
        text: 'On RTX Spark and DGX Spark, System One offers new NVFP4-MXFP8 builds of Clairic, which read long text about twice as fast as 0.0.33 did on RTX Spark.',
        pr: 550,
      },
      {
        type: 'improved',
        text: "In Work, Node.js commands show their own icon, and on Windows a command run through its .exe or .cmd file shows its program's icon too.",
        pr: 544,
      },
      {
        type: 'fixed',
        text: 'On Macs with 96 GB of memory or more, Qwen4-35B-A3B UD-Q6_K loads in 3 to 4 seconds again and takes over 20 GB less memory.',
        pr: 552,
      },
      {
        type: 'fixed',
        text: 'On Macs with 16 GB of memory or less, Qwen3 no longer slows down from swapping right after it loads.',
        pr: 540,
      },
      {
        type: 'fixed',
        text: 'In System One on a Mac, Auto-detect with an image no longer fails with a grammar error.',
        pr: 545,
      },
      {
        type: 'fixed',
        text: "In Work, Qwen4 no longer stops with an error when a file or tool output quotes the model's image markers.",
        pr: 554,
      },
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
