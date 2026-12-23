/**
 * The notice router: which device tells the person about a notice of the Control Panel, and when. The rules are the
 * "Where" table of docs/notifications.md.
 *
 * A subject has one notice at most. It is weighed when it comes, and again when the window gets or loses the focus, the
 * page or the viewers change, the screen locks or unlocks, and every {@link POLL_MS} while it waits for a phone or for
 * the person. This computer is asked once for each notice, and a phone gets each notice once.
 *
 * A `tell`, a message of Personal, follows the same table with its own setting on each device. It waits on Personal's
 * page and not in the Control Panel process, so it outlives that process, and only its end takes it back. A page that is
 * open on a phone holds no push of a tell back: the page can be covered or scrolled away, and only the phone knows that.
 * The page here can be too, so a tell that came while it was in front comes here once the person is gone from it, unless
 * it ended: a card that was seen ends its tell.
 *
 * Electron-free: the window, the notification, the idle time and the phones arrive through {@link NoticeRouterDeps}.
 */

import type { Notice, NoticeEvent, NoticeViewers } from '@mlx-node/dashboard';

import { fixedWords, PERSONAL_SUBJECT, type PushSender, type PushTarget, wantsPush } from '../remote/push-types.js';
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

/** Kept equal to the names in `packages/dashboard/src/notices/types.ts`. */
export const TELL_PREFIX = 'tell:';
export const TELLS_HELD_SUBJECT = 'tell:held';
/** The route of Personal. */
const PERSONAL_PAGE = '/personal';

/** A button of a notification, where the system has them. */
export interface SystemNoticeButton {
  label: string;
  onPress(): void;
}

export interface SystemNotice {
  /** The notice's id. */
  id: string;
  title: string;
  body: string;
  silent: boolean;
  /** Stays on the screen until the person acts, where the system can do that. */
  sticky: boolean;
  buttons: readonly SystemNoticeButton[];
  onClick(): void;
  /** The system did not show it. The word of that comes after {@link NoticeRouterDeps.notify} returned. */
  onFailed(): void;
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
  /** Done or Later on the message of a notification. False: nobody took it. */
  answer(messageId: string, answer: 'done' | 'later'): Promise<boolean>;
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
  /** The Control Panel child ended, and its requests with it. The messages of Personal still wait. */
  childGone(): void;
  /** The app quits. */
  dispose(): void;
}

interface Entry {
  readonly notice: Notice;
  /** This computer had its turn: the notification came up, or a rule or a switch kept it back. */
  asked: boolean;
  shown: { close(): void } | null;
  /** The system did not show a message of Personal: it comes again at {@link retry}. */
  failed: boolean;
  /** The person looked at it in this window. */
  seen: boolean;
  /** A message that came while a paired device had Personal open: the person is there, so no phone waits. */
  readonly openThere: boolean;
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
    if (isPersonal(subject)) return deps.windowPage() === PERSONAL_PAGE;
    return subject.startsWith(DOWNLOAD_PREFIX) || viewers.local.includes(subject);
  }

  /** A paired device has the subject open. Its page of Personal has every message. */
  function openOnPeer(subject: string): boolean {
    return viewers.peer.includes(isPersonal(subject) ? PERSONAL_SUBJECT : subject);
  }

  /** Whether this computer's switches and the table let it show the notice. */
  function tellsHere(notice: Notice, away: boolean): boolean {
    const { needs, finished, tells } = deps.settings();
    if (notice.kind === 'tell') return tells !== 'off';
    if (notice.needsPerson) return needs;
    if (!finished || notice.fromPeer) return false;
    if (away || notice.kind === 'failed' || notice.kind === 'download') return true;
    return notice.tookMs === null || notice.tookMs >= MIN_WORK_MS;
  }

  function showHere(entry: Entry): Entry['shown'] {
    const { notice } = entry;
    const { sound, tells } = deps.settings();
    const { title, body } = notice.kind === 'tell' && tells === 'fixed' ? fixedWords(notice) : notice;
    return deps.notify({
      id: notice.id,
      title,
      body,
      silent: sound === 'off' || (sound === 'needs' && !notice.needsPerson),
      sticky: notice.needsPerson,
      buttons: buttonsOf(notice),
      onClick: () => attempt(() => clicked(notice), undefined),
      onFailed: () => {
        entry.shown = null;
        entry.failed = notice.kind === 'tell';
      },
    });
  }

  /**
   * The person is at the window or was a moment ago, and may have allowed the notifications since. Only such an event
   * asks the system again, never the poll or the failure itself: a system that says no would be asked forever.
   */
  function retry(): void {
    for (const entry of live.values()) {
      if (!entry.failed) continue;
      entry.failed = false;
      entry.asked = false;
    }
  }

  function buttonsOf(notice: Notice): SystemNoticeButton[] {
    const messageId = messageOf(notice.subject);
    if (messageId === null) return [];
    const button = (label: string, answer: 'done' | 'later'): SystemNoticeButton => ({
      label,
      onPress: () => void press(notice, messageId, answer),
    });
    return [button('Done', 'done'), button('Later', 'later')];
  }

  /** The message ends with the withdraw of the Control Panel. Without one the person sees that it still waits. */
  async function press(notice: Notice, messageId: string, answer: 'done' | 'later'): Promise<void> {
    if (disposed) return;
    const entry = live.get(notice.subject);
    if (entry?.notice !== notice) return;
    hideHere(entry);
    let taken = false;
    try {
      taken = await deps.answer(messageId, answer);
    } catch (error) {
      deps.report(error);
    }
    if (taken || disposed || live.get(notice.subject) !== entry || entry.shown !== null) return;
    if (inFront(notice.subject)) return;
    entry.shown = attempt(() => showHere(entry), null);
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
    if (notice.fromPeer || entry.openThere) return 'now';
    if (!notice.needsPerson && entry.seen) return 'never';
    if (away) return 'now';
    return notice.needsPerson && !entry.seen && age >= PHONE_AFTER_MS ? 'now' : 'later';
  }

  /** The phones that want the notice and did not get it. */
  function missing(entry: Entry, targets: readonly PushTarget[]): PushTarget[] {
    const { notice, pushed } = entry;
    return targets.filter((target) => wantsPush(target, notice) && !pushed.has(target.deviceId));
  }

  function weigh(entry: Entry, away: boolean, targets: readonly PushTarget[]): void {
    const { notice } = entry;
    const isOpenThere = openOnPeer(notice.subject);
    if (isOpenThere) hideHere(entry);
    if (isOpenThere && notice.kind !== 'tell') {
      // A request still waits once the person leaves it there.
      if (!staysOpen(notice)) live.delete(notice.subject);
      return;
    }
    const looks = !away && inFront(notice.subject);
    if (looks) {
      entry.seen = true;
      hideHere(entry);
    } else if (!isOpenThere && !entry.asked && tellsHere(notice, away)) {
      entry.shown = attempt(() => showHere(entry), null);
    }
    if (!isOpenThere && !(looks && notice.kind === 'tell')) entry.asked = true;
    if (phoneDue(entry, away) === 'now') {
      for (const { deviceId } of missing(entry, targets)) {
        entry.pushed.add(deviceId);
        attempt(() => deps.push?.send(deviceId, notice), undefined);
      }
    }
    if (looks && !staysOpen(notice)) live.delete(notice.subject);
  }

  function pass(entries: Iterable<Entry>): void {
    const away = isAway();
    const targets = attempt(() => deps.push?.targets() ?? [], []);
    for (const entry of entries) weigh(entry, away, targets);
    const waits = [...live.values()].some(
      (entry) =>
        (entry.notice.kind === 'tell' || !openOnPeer(entry.notice.subject)) &&
        // The person comes back to a window that already shows the subject, or leaves the desk while it does: no event
        // tells that.
        (((entry.shown !== null || !entry.asked) && inFront(entry.notice.subject)) ||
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
   * The notice is over. A phone's push is taken back for a request and a message: what `clear` says on the phone is
   * wrong for an end. `keep`: the phones where the next notice of the subject already took its place.
   */
  function end(entry: Entry, keep?: ReadonlySet<string>): void {
    const { notice } = entry;
    if (live.get(notice.subject) === entry) live.delete(notice.subject);
    hideHere(entry);
    if (!staysOpen(notice)) return;
    for (const deviceId of entry.pushed) {
      if (keep?.has(deviceId) === true) continue;
      attempt(() => deps.push?.withdraw(deviceId, { id: notice.id, subject: notice.subject }), undefined);
    }
  }

  function show(notice: Notice): void {
    const before = live.get(notice.subject);
    if (before?.notice.id === notice.id) return;
    if (before !== undefined) hideHere(before);
    const openThere = notice.kind === 'tell' && openOnPeer(notice.subject);
    const entry: Entry = {
      notice,
      asked: false,
      shown: null,
      failed: false,
      seen: false,
      openThere,
      pushed: new Set(),
    };
    live.set(notice.subject, entry);
    pass([entry]);
    if (before !== undefined) end(before, entry.pushed);
  }

  /** The process of the requests is gone. A message still waits, so no phone loses it. */
  function endRequests(): void {
    viewers = { local: [], peer: [] };
    for (const entry of live.values()) {
      if (entry.notice.kind !== 'tell') end(entry);
    }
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
            // A Control Panel does not know the notices of the one before it, only that the message is over.
            if (entry === undefined || (entry.notice.id !== event.id && entry.notice.kind !== 'tell')) return;
            end(entry);
            pass([]);
            return;
          }
          case 'viewers':
            viewers = event.viewers;
            pass(live.values());
        }
      }),
    windowChanged: () =>
      run(() => {
        retry();
        pass(live.values());
      }),
    locked: () =>
      run(() => {
        screenLocked = true;
        pass(live.values());
      }),
    unlocked: () =>
      run(() => {
        screenLocked = false;
        retry();
        pass(live.values());
      }),
    childGone: () =>
      run(() => {
        endRequests();
        pass(live.values());
      }),
    dispose: () => {
      run(() => {
        endRequests();
        // Nobody is left to hear a click on them.
        for (const entry of live.values()) hideHere(entry);
        stopPoll();
      });
      disposed = true;
    },
  };
}

/** Waits for the person after they looked at it, or until something ends it. */
function staysOpen(notice: Notice): boolean {
  return notice.needsPerson || notice.kind === 'tell';
}

function isPersonal(subject: string): boolean {
  return subject === PERSONAL_SUBJECT || subject.startsWith(TELL_PREFIX);
}

/** The message a notice is about; null for the messages of a night, and for every other notice. */
function messageOf(subject: string): string | null {
  return subject.startsWith(TELL_PREFIX) && subject !== TELLS_HELD_SUBJECT ? subject.slice(TELL_PREFIX.length) : null;
}

function targetOf(notice: Notice): OpenTarget | null {
  if (notice.subject === IMAGES_SUBJECT) return { kind: 'images' };
  if (notice.subject.startsWith(DOWNLOAD_PREFIX)) return { kind: 'models' };
  const message = messageOf(notice.subject);
  if (message !== null) return { kind: 'personal', message };
  if (isPersonal(notice.subject)) return { kind: 'personal' };
  return notice.mode === null ? null : { kind: 'conversation', id: notice.subject, mode: notice.mode };
}
