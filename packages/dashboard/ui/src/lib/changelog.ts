/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'images' | 'pair-phone' | 'cache-page';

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
    version: '0.0.35',
    date: '2026-12-17',
    highlights: [
      {
        title: 'Make pictures on your Mac',
        text: 'On the new Images page you write what you want to see, watch the picture form step by step, then say what to change. Every version stays, and it all runs on your Mac, which needs Apple silicon and 32 GB of memory or more.',
        demo: 'images',
      },
      {
        title: 'Use Portato from your iPhone',
        text: "Pair an iPhone or iPad to use your computer's Chat, Work, Images and Engine pages, at home or away through Cloudflare. It is a preview for iOS 26 that you build with Xcode.",
        demo: 'pair-phone',
      },
      {
        title: 'Every disk cache on one page',
        text: 'The Cache page now lists the cache of each model beside the shared one. Select a cache to see its size and how often it helps, or delete the ones you no longer need.',
        demo: 'cache-page',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'From a chat, Make a picture sends your words to the Images page, and Open in Images takes a picture there so you can change it.',
        pr: 579,
      },
      {
        type: 'new',
        text: 'With the mlx command, mlx serve can turn speech into text with Cohere Transcribe 2.0 and give the time of each word.',
        pr: 563,
      },
      {
        type: 'new',
        text: 'With the mlx command, mlx tts and mlx serve can read text aloud with Fish Audio S2-Pro, also in a voice you give them.',
        pr: 571,
      },
      {
        type: 'improved',
        text: "The Models page and the model picker mark the version of a model that fits your computer's memory as Recommended.",
        pr: 569,
      },
      {
        type: 'improved',
        text: 'A new conversation starts on the model that is already in memory. With none in memory, it takes the model you picked last, or Qwen4-35B-A3B the first time.',
        pr: 569,
      },
      {
        type: 'improved',
        text: 'On a Mac, Qwen4-35B-A3B has fewer long pauses when several answers run at the same time.',
        pr: 564,
      },
      {
        type: 'fixed',
        text: 'A device that you pair again no longer shows twice in Settings › Remote, and Forget now ends the pairing on both devices.',
        pr: 581,
      },
      {
        type: 'fixed',
        text: 'An email draft in a conversation you forked can be sent only once.',
        pr: 569,
      },
      {
        type: 'fixed',
        text: 'Open in Gmail and Check in Gmail open the right message again, not a page that is not found.',
        pr: 565,
      },
      {
        type: 'fixed',
        text: 'Messages from QQ Mail no longer show codes such as &nbsp; in their text.',
        pr: 565,
      },
      {
        type: 'fixed',
        text: 'On Windows, an answer no longer stops when the computer is very busy.',
        pr: 567,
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
