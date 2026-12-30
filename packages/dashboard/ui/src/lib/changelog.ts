/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'voice-input';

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
    version: '0.0.39',
    date: '2026-12-30',
    highlights: [
      {
        title: 'Use your voice in Chat and Work',
        text: 'With the local engine, click the microphone beside Send and speak. Portato cleans up your words, translates them or rewrites your draft, and you check the text before it goes in. You need a speech model such as Qwen3-ASR; the panel shows how to add one.',
        demo: 'voice-input',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'In the terminal, use "mlx dictate" with a WAV file, text or, on a Mac, the microphone.',
        pr: 621,
      },
      {
        type: 'new',
        text: 'Choose how full a conversation gets before the agent summarizes it: set "Auto-compact at" in the Context panel. Each model has its own limit, for all its quants and conversations.',
        pr: 623,
      },
      {
        type: 'new',
        text: 'When you choose your first model on a computer with 32 GB of memory or more, Muse Glimmer 1.5 has a card of its own with its download size, speed and coding score.',
        pr: 645,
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
