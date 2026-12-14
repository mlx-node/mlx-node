/**
 * The newest version's notes: the app's What's new window shows them after an upgrade. A release sets the entry's
 * `date`. The next version's entry moves this one and its demos to the website's history
 * (`website/src/data/changelog-history.ts`), which keeps every older version for `/changelog`.
 */
import { compareAppVersions } from '../../../src/app-version.js';

export type ChangeType = 'new' | 'improved' | 'fixed';

/** A highlight's mini demo in the app dialog, drawn from the app's own components with example data. */
export type DemoKey = 'agent-browser' | 'onepassword-fill' | 'remote-engine';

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
    version: '0.0.33',
    date: '2026-12-10',
    highlights: [
      {
        title: 'The agent can use a browser',
        text: 'In Chat and Work, the agent opens a page in Peek and clicks, types, presses keys and reads while you watch. It asks before its first click, typing or key press on a site unless Work is set to Bypass, and after reading mail (Ask before web and browser) opening pages and typing still ask even in Bypass. You can take over or stop it at any time.',
        demo: 'agent-browser',
      },
      {
        title: 'Sign in with 1Password',
        text: 'Connect the 1Password app in Settings › Integrations, and Peek fills your logins and one-time codes after you approve. Your passwords stay in 1Password, and the model never sees them.',
        demo: 'onepassword-fill',
      },
      {
        title: "Start a paired device's engine",
        text: 'When the engine of your other device is off, Portato says why and starts it with one click. You can also download models to that device from your Models page.',
        demo: 'remote-engine',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'In Peek, 1Password can also save a new login, or make a strong password for you when you sign up.',
        pr: 533,
      },
      {
        type: 'new',
        text: '"Agents can ask to sign in" in Settings › Integrations lets the agent ask for a saved login. It is off until you turn it on, and you approve each fill on this device.',
        pr: 533,
      },
      {
        type: 'new',
        text: "A web search API key or a remote server's token can come from 1Password. Portato reads it only when it needs it.",
        pr: 533,
      },
      {
        type: 'new',
        text: 'On Mac and Linux, Portato stops a Work command that uses too much memory, so your conversation can go on.',
        pr: 537,
      },
      {
        type: 'improved',
        text: 'Work now keeps the sign-ins of your MCP servers in an encrypted store locked by your keychain. Sign in to each server again after this update.',
        pr: 535,
      },
      {
        type: 'improved',
        text: 'The engine now starts without a model, and a model you download answers without an engine restart.',
        pr: 536,
      },
      {
        type: 'improved',
        text: 'In Settings › Remote, "Inference only" is now "Engine only". Devices you already paired this way can also download models to this device, and start or stop its engine.',
        pr: 536,
      },
      {
        type: 'improved',
        text: 'On RTX Spark, Qwen4 reads prompts about 48% faster in a long agent session.',
        pr: 538,
      },
      {
        type: 'improved',
        text: 'On RTX Spark, Qwen4 writes 13 to 18% faster when 2 to 4 answers run at once.',
        pr: 532,
      },
      {
        type: 'improved',
        text: 'On RTX Spark, the cache of a long Qwen4 chat takes less than a third of the memory it took before.',
        pr: 534,
      },
      {
        type: 'improved',
        text: "In Work, a subagent's view shows its steps with the same icons and rows as the main thread.",
        pr: 537,
      },
      {
        type: 'fixed',
        text: 'On RTX Spark, unloading Qwen4 gives its memory back.',
        pr: 532,
      },
      {
        type: 'fixed',
        text: 'A new Work chat keeps its folder after you delete the last conversation of that project.',
        pr: 537,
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
