/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'thread-pictures' | 'start-model' | 'nemochonk';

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
    version: '0.0.38',
    date: '2026-12-20',
    highlights: [
      {
        title: 'See the pictures the model reads',
        text: 'When the model opens a picture or a PDF page, or takes a screenshot of a web page, you now see it in the conversation, on your computer and on your iPhone. Click or tap it for the full size.',
        demo: 'thread-pictures',
      },
      {
        title: 'One model on all your devices',
        text: 'Your computer, a paired computer and your iPhone now start a new conversation on the same model: the one your computer has in memory, or the one it used last. A model you pick in one conversation changes no other one.',
        demo: 'start-model',
      },
      {
        title: "Run Mistral's NemoChonk Nano",
        text: 'This preview model reads text and pictures, on a Mac with Apple silicon. Run "~/.mlx-node/bin/mlx download model -m mistralai/NemoChonk-Nano-95B-A7B-Preview" in a terminal to download it (63.3 GB), then pick it in the model menu. We tested it on a Mac with 128 GB of memory.',
        demo: 'nemochonk',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'The Engine page shows how much memory the cache of your conversations uses, as "KV cache pool".',
        pr: 596,
      },
      {
        type: 'improved',
        text: 'On Windows and Linux, Portato uses the words of that system, such as "this PC" and "File Explorer", and Work shows only the name of a Windows folder, not its whole path.',
        pr: 592,
      },
      {
        type: 'improved',
        text: 'In Work, the model waits for the report of a workflow it started and no longer does the same research again.',
        pr: 594,
      },
      {
        type: 'improved',
        text: 'The side menu of the iPhone app opens faster.',
        pr: 598,
      },
      {
        type: 'fixed',
        text: 'On Windows, Portato now brings its own agent, so Work uses the newest one, and the model no longer reads a long conversation from the start again at each message.',
        pr: 599,
      },
      {
        type: 'fixed',
        text: 'In the Microsoft Store version on Windows, the engine no longer stops right after it starts.',
        pr: 593,
      },
      {
        type: 'fixed',
        text: "Two conversations on different models no longer unload each other's model before the answer starts.",
        pr: 597,
      },
      {
        type: 'fixed',
        text: 'The iPhone app no longer shows "Connecting to" your computer each time you return to it.',
        pr: 598,
      },
      {
        type: 'fixed',
        text: 'In the iPhone app, closing a long thought no longer leaves a large empty space.',
        pr: 597,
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
