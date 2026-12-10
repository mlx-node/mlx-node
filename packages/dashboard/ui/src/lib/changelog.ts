/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'remote-cloudflare' | 'qwen4-speed' | 'work-web';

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
    version: '0.0.32',
    date: '2026-12-09',
    highlights: [
      {
        title: 'Reach your device from anywhere',
        text: 'Click Set up in Settings › Remote and approve Portato in your free Cloudflare account. Away from home, your paired devices then reach this one through your own relay, encrypted end to end so Cloudflare cannot read it.',
        demo: 'remote-cloudflare',
      },
      {
        title: 'Qwen4 writes twice as fast',
        text: 'On an M5 Max, Qwen4-35B-A3B with its MTP weights now writes about 175 tokens a second, up from 74. Its first answer about 12 images comes almost 3 times sooner.',
        demo: 'qwen4-speed',
      },
      {
        title: 'Web search in Work',
        text: 'Work now searches and reads the web with the provider you set up for Chat. The pages it used show as sources in the thread.',
        demo: 'work-web',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Remote names each device by its kind: Mac, RTX Spark or DGX Spark. Nearby devices and saved hosts show the kind beside the address.',
        pr: 529,
      },
      {
        type: 'improved',
        text: 'On your network, a paired device connects directly and skips Cloudflare. It uses the relay only away from home, and the relay passes on only data that Portato encrypts end to end.',
        pr: 529,
      },
      {
        type: 'new',
        text: "Copy address in Settings › Remote gives an address that holds the relay's key, so you can pair a device that is already away from home.",
        pr: 529,
      },
      {
        type: 'new',
        text: 'Turn off in the Cloudflare row deletes the relay from your Cloudflare account. Paired devices still connect on your network.',
        pr: 529,
      },
      {
        type: 'new',
        text: 'If your Cloudflare sign-in reaches more than one account, the Cloudflare row asks which account gets the relay.',
        pr: 529,
      },
      {
        type: 'new',
        text: 'Settings › Remote has a How it works card: pair your devices, pick one in the title bar, use its models, and see how your data stays private away from home.',
        pr: 528,
      },
      {
        type: 'improved',
        text: "With another Mac's engine, the model picker groups each model's quantizations under one row, the same as on that Mac.",
        pr: 528,
      },
      {
        type: 'improved',
        text: 'Qwen4 reads a long chat with images 2.3 to 2.5 times faster past 180K tokens.',
        pr: 524,
      },
      {
        type: 'improved',
        text: 'When one answer is read slowly, the other answers on the same model keep their speed.',
        pr: 522,
      },
      {
        type: 'improved',
        text: 'On RTX Spark and DGX Spark, Hy4-flash runs up to 4 answers at once, keeps its cache between turns, and drafts with the Hy4-flash-DFly2-B6 model.',
        pr: 527,
      },
      {
        type: 'improved',
        text: 'On RTX Spark, Qwen4-35B-A3B NVFP4 reads a long prompt up to 82% faster, writes 4 answers at once about 4 times faster, and keeps its cache when you restart Portato.',
        pr: 530,
      },
      {
        type: 'fixed',
        text: 'The title bar pill no longer cuts the bottom of letters such as the g in Engine.',
        pr: 528,
      },
      {
        type: 'fixed',
        text: 'Send now with files or folders now says that the message runs as its own turn.',
        pr: 528,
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
