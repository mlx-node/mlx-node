/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'notify' | 'any-file' | 'picture-model';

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
    version: '0.0.36',
    date: '2026-12-18',
    highlights: [
      {
        title: 'Know when Portato needs you',
        text: 'Your computer shows a notification when an approval or a question waits for you, and when long work is finished. Turn them on in the iPhone app too, and your phone tells you when you are away.',
        demo: 'notify',
      },
      {
        title: 'Give Work any file',
        text: 'Add a video, an archive or any other file to a message, and the agent in Work opens it from where it is on your disk. From an iPhone, the file goes to your computer first.',
        demo: 'any-file',
      },
      {
        title: 'One model for all your pictures',
        text: 'Images now makes, changes and combines pictures with Qwen-Image-2.1, a 15.3 GB download instead of 45.5 GB, on a Mac with 16 GB of memory or more. The older picture models no longer run, so download it on the Images page. Its license is for non-commercial research and evaluation.',
        demo: 'picture-model',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'You can install the beta of Portato for iPhone with TestFlight, without Xcode. The link is on portato.si.',
        pr: 573,
      },
      {
        type: 'new',
        text: 'Settings › Notifications has a switch for what needs you, a switch for finished work, and the sound.',
        pr: 586,
      },
      {
        type: 'improved',
        text: 'Large pictures on the Images page now have about 4 megapixels, for example 2048 by 2048 pixels.',
        pr: 585,
      },
      {
        type: 'improved',
        text: 'In the iPhone app, a tap outside the message box puts the keyboard away on every page.',
        pr: 589,
      },
      {
        type: 'fixed',
        text: 'In the iPhone app, the message box is empty after Send with a Pinyin keyboard.',
        pr: 586,
      },
      {
        type: 'fixed',
        text: 'In the iPhone app, Return on a hardware keyboard keeps the Pinyin letters you typed.',
        pr: 590,
      },
      {
        type: 'fixed',
        text: 'On the New screen, the note about a file that Chat refused goes away when you switch to Work.',
        pr: 588,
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
