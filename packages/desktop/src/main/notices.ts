/**
 * The notice router: which device tells the person about a notice of the Control Panel, and when. The rules are the
 * "Where" table of docs/notifications.md.
 *
 * A subject has one notice at most. It is weighed when it comes, and again when the window gets or loses the focus, the
 * page or the viewers change, the screen locks or unlocks, and every {@link POLL_MS} while it waits for a phone or for
 * the person. This computer is asked once for each notice, and a phone gets each notice once.
 *
 * Electron-free: the window, the notification, the idle time and the phones arrive through {@link NoticeRouterDeps}.
 */

import type { Notice, NoticeEvent, NoticeViewers } from '@mlx-node/dashboard';

import type { PushSender, PushTarget } from '../remote/push-types.js';
import type { NotificationSettings } from './settings.js';
import type { OpenTarget } from './window-policy.js';

/** A short answer comes while the person still remembers the app. */
export const MIN_WORK_MS = 10_000;
/** Nobody reads an approval without a touch of the mouse for so long. */
export const AWAY_IDLE_MS = 120_000;
/** The person at the desk answers there first. */
export const PHONE_AFTER_MS = 180_000;
/** A person who left long after the answer was ready saw it, or does not need it. */
export const END_FRESH_MS = 600_000;
export const POLL_MS = 15_000;

/** Kept equal to `IMAGES_SUBJECT` in `packages/dashboard/src/notices/types.ts`: MAIN imports no dashboard value. */
export const IMAGES_SUBJECT = 'images';
/** The route of the Images page. */
const IMAGES_PAGE = '/images';
/** `download:<job id>`: no conversation, and every page shows the downloads. */
const DOWNLOAD_PREFIX = 'download:';

export interface SystemNotice {
  /** The notice's id. */
  id: string;
  title: string;
  body: string;
  silent: boolean;
  /** Stays on the screen until the person acts, where the system can do that. */
  sticky: boolean;
  onClick(): void;
}

export interface NoticeRouterDeps {
  /** This computer's switches, read when a notice comes. */
  settings(): NotificationSettings;
  /** The window shows this computer's own app, not another one over Remote Control. */
  ownApp(): boolean;
  /** The window is visible and has the focus. */
  windowFocused(): boolean;
  /** The path of the page in the window; null without one. */
  windowPage(): string | null;
  /** The Control Panel child runs. */
  running(): boolean;
  /** Seconds since the last input. A throw, or no number, counts as a computer in use. */
  idleSeconds(): number;
  /** Show a system notification; null where there are none. The result is kept while the notification may be clicked. */
  notify(notice: SystemNotice): { close(): void } | null;
  /** Bring the window to the front. */
  show(): void;
  /** Bring the window to the front and open the target in it. */
  open(target: OpenTarget): void;
  /** The paired phones. Absent: no phone is told. */
  push?: PushSender;
  now(): number;
  /** `setTimeout`, returning its cancel. */
  delay(fn: () => void, ms: number): () => void;
  report(error: unknown): void;
}

/** Nothing here throws. */
export interface NoticeRouter {
  event(event: NoticeEvent): void;
  /** The window got or lost the focus, or went to another page. */
  windowChanged(): void;
  locked(): void;
  unlocked(): void;
  /** The Control Panel child ended, and its requests with it. */
  childGone(): void;
  /** The app quits. */
  dispose(): void;
}

interface Entry {
  readonly notice: Notice;
  /** This computer had its turn: the notification came up, or a rule or a switch kept it back. */
  asked: boolean;
  shown: { close(): void } | null;
  /** The person looked at it in this window. */
  seen: boolean;
  /** The phones that got it. */
  readonly pushed: Set<string>;
}

export function createNoticeRouter(deps: NoticeRouterDeps): NoticeRouter {
  const live = new Map<string, Entry>();
  let viewers: NoticeViewers = { local: [], peer: [] };
  let screenLocked = false;
  let cancelPoll: (() => void) | null = null;
  let disposed = false;

  function attempt<T>(fn: () => T, fallback: T): T {
    try {
      return fn();
    } catch (error) {
      deps.report(error);
      return fallback;
    }
  }

  function isAway(): boolean {
    if (screenLocked) return true;
    try {
      return deps.idleSeconds() * 1000 >= AWAY_IDLE_MS;
    } catch {
      return false;
    }
  }

  /** The window in front shows the subject, whether or not the person is there. */
  function inFront(subject: string): boolean {
    if (!deps.ownApp() || !deps.running() || !deps.windowFocused()) return false;
    // No viewer tells of the pictures: their stream is open on every page, for the sidebar.
    if (subject === IMAGES_SUBJECT) return deps.windowPage() === IMAGES_PAGE;
    return subject.startsWith(DOWNLOAD_PREFIX) || viewers.local.includes(subject);
  }

  /** Whether this computer's switches and the table let it show the notice. */
  function tellsHere(notice: Notice, away: boolean): boolean {
    const { needs, finished } = deps.settings();
    if (notice.needsPerson) return needs;
    if (!finished || notice.fromPeer) return false;
    if (away || notice.kind === 'failed' || notice.kind === 'download') return true;
    return notice.tookMs === null || notice.tookMs >= MIN_WORK_MS;
  }

  function showHere(notice: Notice): Entry['shown'] {
    const { sound } = deps.settings();
    return deps.notify({
      id: notice.id,
      title: notice.title,
      body: notice.body,
      silent: sound === 'off' || (sound === 'needs' && !notice.needsPerson),
      sticky: notice.needsPerson,
      onClick: () => attempt(() => clicked(notice), undefined),
    });
  }

  function hideHere(entry: Entry): void {
    const { shown } = entry;
    entry.shown = null;
    if (shown !== null) attempt(() => shown.close(), undefined);
  }

  function clicked(notice: Notice): void {
    if (disposed) return;
    const entry = live.get(notice.subject);
    if (entry?.notice === notice) hideHere(entry);
    const target = targetOf(notice);
    // Over Remote Control the window shows another computer, which does not have this subject.
    if (target === null || !deps.ownApp()) deps.show();
    else deps.open(target);
  }

  function phoneDue(entry: Entry, away: boolean): 'now' | 'later' | 'never' {
    const { notice } = entry;
    const age = deps.now() - notice.at;
    if (!notice.needsPerson && age > END_FRESH_MS) return 'never';
    if (away || notice.fromPeer) return 'now';
    return notice.needsPerson && !entry.seen && age >= PHONE_AFTER_MS ? 'now' : 'later';
  }

  /** The phones that want the notice and did not get it. */
  function missing(entry: Entry, targets: readonly PushTarget[]): PushTarget[] {
    const { notice, pushed } = entry;
    return targets.filter(
      (target) => (notice.needsPerson ? target.needsPerson : target.finished) && !pushed.has(target.deviceId),
    );
  }

  function weigh(entry: Entry, away: boolean, targets: readonly PushTarget[]): void {
    const { notice } = entry;
    if (viewers.peer.includes(notice.subject)) {
      hideHere(entry);
      // A request still waits once the person leaves it there.
      if (!notice.needsPerson) live.delete(notice.subject);
      return;
    }
    const looks = !away && inFront(notice.subject);
    if (looks) {
      entry.seen = true;
      hideHere(entry);
    } else if (!entry.asked && tellsHere(notice, away)) {
      entry.shown = attempt(() => showHere(notice), null);
    }
    entry.asked = true;
    if (phoneDue(entry, away) === 'now') {
      for (const { deviceId } of missing(entry, targets)) {
        entry.pushed.add(deviceId);
        attempt(() => deps.push?.send(deviceId, notice), undefined);
      }
    }
    if (looks && !notice.needsPerson) live.delete(notice.subject);
  }

  function pass(entries: Iterable<Entry>): void {
    const away = isAway();
    const targets = attempt(() => deps.push?.targets() ?? [], []);
    for (const entry of entries) weigh(entry, away, targets);
    const waits = [...live.values()].some(
      (entry) =>
        !viewers.peer.includes(entry.notice.subject) &&
        // The person comes back to a window that already shows the subject: no event tells that.
        ((entry.shown !== null && inFront(entry.notice.subject)) ||
          (phoneDue(entry, away) === 'later' && missing(entry, targets).length > 0)),
    );
    if (!waits) stopPoll();
    else if (cancelPoll === null) {
      cancelPoll = deps.delay(() => {
        cancelPoll = null;
        run(() => pass(live.values()));
      }, POLL_MS);
    }
  }

  function stopPoll(): void {
    const cancel = cancelPoll;
    cancelPoll = null;
    cancel?.();
  }

  /**
   * The notice is over. A phone's push is taken back only for a request: what `clear` says on the phone is wrong for an
   * end. `keep`: the phones where the next notice of the subject already took its place.
   */
  function end(entry: Entry, keep?: ReadonlySet<string>): void {
    const { notice } = entry;
    if (live.get(notice.subject) === entry) live.delete(notice.subject);
    hideHere(entry);
    if (!notice.needsPerson) return;
    for (const deviceId of entry.pushed) {
      if (keep?.has(deviceId) === true) continue;
      attempt(() => deps.push?.withdraw(deviceId, { id: notice.id, subject: notice.subject }), undefined);
    }
  }

  function show(notice: Notice): void {
    const before = live.get(notice.subject);
    if (before?.notice.id === notice.id) return;
    if (before !== undefined) hideHere(before);
    const entry: Entry = { notice, asked: false, shown: null, seen: false, pushed: new Set() };
    live.set(notice.subject, entry);
    pass([entry]);
    if (before !== undefined) end(before, entry.pushed);
  }

  function clear(): void {
    viewers = { local: [], peer: [] };
    for (const entry of live.values()) end(entry);
    stopPoll();
  }

  function run(fn: () => void): void {
    if (!disposed) attempt(fn, undefined);
  }

  return {
    event: (event) =>
      run(() => {
        switch (event.op) {
          case 'show':
            show(event.notice);
            return;
          case 'withdraw': {
            const entry = live.get(event.subject);
            if (entry?.notice.id !== event.id) return;
            end(entry);
            pass([]);
            return;
          }
          case 'viewers':
            viewers = event.viewers;
            pass(live.values());
        }
      }),
    windowChanged: () => run(() => pass(live.values())),
    locked: () =>
      run(() => {
        screenLocked = true;
        pass(live.values());
      }),
    unlocked: () =>
      run(() => {
        screenLocked = false;
        pass(live.values());
      }),
    childGone: () => run(clear),
    dispose: () => {
      run(clear);
      disposed = true;
    },
  };
}

function targetOf(notice: Notice): OpenTarget | null {
  if (notice.subject === IMAGES_SUBJECT) return { kind: 'images' };
  if (notice.subject.startsWith(DOWNLOAD_PREFIX)) return { kind: 'models' };
  return notice.mode === null ? null : { kind: 'conversation', id: notice.subject, mode: notice.mode };
}
