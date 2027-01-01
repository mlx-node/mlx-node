/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'personal-watch' | 'answer-view' | 'voice-input';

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
    version: '0.0.40',
    date: '2026-12-31',
    highlights: [
      {
        title: 'Meet Personal, an agent that remembers',
        text: 'Personal is a new page beside Chat and Work, and in the iPhone app. Tell it what to remember, when to remind you or which page to watch, and it goes on with your own model after you close the window.',
        demo: 'personal-watch',
      },
      {
        title: 'Answers you can see and use',
        text: 'In Chat, the model can now draw cards, tables, charts, timelines and maps in its answer. Move a slider or change a number, and the results follow, on your computer and on your iPhone.',
        demo: 'answer-view',
      },
      {
        title: 'Use your voice in Chat and Work',
        text: 'With the local engine, click the microphone beside Send and speak. Portato cleans up your words, translates them or rewrites your draft, and you check the text before it goes in. You need a speech model such as Qwen3-ASR; the panel shows how to add one.',
        demo: 'voice-input',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'On a Mac, turn on iMessage in Settings › Integrations, and the agent can search and read your messages and prepare a reply. Only you send it.',
        pr: 619,
      },
      {
        type: 'new',
        text: 'Personal can read your Gmail, iMessage and GitHub too, after you turn on "Use in Personal" for each one in Settings › Integrations.',
        pr: 650,
      },
      {
        type: 'new',
        text: 'Muse Glimmer 1.5 30B is on the Models page, for computers with 24 GB of memory or more.',
        pr: 611,
      },
      {
        type: 'new',
        text: 'When you choose your first model on a computer with 32 GB of memory or more, Muse Glimmer 1.5 has a card of its own with its download size, speed and coding score.',
        pr: 645,
      },
      {
        type: 'new',
        text: 'Turn on Standby on the Engine page to keep the chat model in memory, so the first answer after a break does not wait for the model to load.',
        pr: 635,
      },
      {
        type: 'new',
        text: 'Choose how full a conversation gets before the agent summarizes it: set "Auto-compact at" in the Context panel. Each model has its own limit, for all its quants and conversations.',
        pr: 623,
      },
      {
        type: 'new',
        text: 'Choose how long an answer can get: set "Max output tokens" in Settings › Coding, or in Settings on the iPhone.',
        pr: 606,
      },
      {
        type: 'new',
        text: 'On a computer with 24 GB of memory or more, the Images page can turn a short prompt into a detailed one before it makes the picture. Get the prompt rewriters under Picture models.',
        pr: 608,
      },
      {
        type: 'new',
        text: 'In the iPhone app, you can enter the API key of a web search provider.',
        pr: 607,
      },
      {
        type: 'new',
        text: 'In the terminal, use "mlx dictate" with a WAV file, text or, on a Mac, the microphone.',
        pr: 621,
      },
      {
        type: 'improved',
        text: 'Qwen4-35B-A3B answers faster when several agents work at the same time, on a Mac with Apple silicon and on an NVIDIA RTX Spark.',
        pr: 677,
      },
      {
        type: 'improved',
        text: 'NemoChonk Nano now runs on an NVIDIA RTX Spark too.',
        pr: 604,
      },
      {
        type: 'improved',
        text: 'The Models page offers Hy4.1-flash in place of Hy4-flash.',
        pr: 673,
      },
      {
        type: 'improved',
        text: 'An open Portato window uses almost no processor time while no model works.',
        pr: 655,
      },
      {
        type: 'improved',
        text: 'The Metrics page shows long ranges, such as 30 days, much faster. After the update it adds up your old turns once.',
        pr: 650,
      },
      {
        type: 'improved',
        text: 'When you change the model, Portato frees the old one first, so the two are not in memory together.',
        pr: 613,
      },
      {
        type: 'improved',
        text: 'The Images page now starts on Fine, which takes longer and draws more detail.',
        pr: 608,
      },
      {
        type: 'improved',
        text: 'Tasks you start with "mlx delegate" use the model Portato has in memory, and show on the Sessions page with their progress. Portato must be open.',
        pr: 670,
      },
      {
        type: 'fixed',
        text: 'An answer no longer shows the raw text of a tool call.',
        pr: 606,
      },
      {
        type: 'fixed',
        text: 'Work conversations with no folder stay under Recents after you restart your Mac.',
        pr: 662,
      },
      {
        type: 'fixed',
        text: 'Cards show their words in full, where some were cut before.',
        pr: 638,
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
