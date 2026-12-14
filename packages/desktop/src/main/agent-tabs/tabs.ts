/**
 * MAIN's agent tabs: one per conversation, at most four. MAIN is the authority for tab state (`driving`, `user`,
 * `stopped`, `idle`): it keeps who uses each tab (owners: a turn, a wake or a run), which owners the user stopped,
 * the ticket that pairs a new `<webview>` with its conversation, and one op at a time per tab. Electron-free: the
 * window code is the {@link AgentTabsHost} and makes the CDP driver of each guest it binds.
 */

import type {
  AgentTabAnswer,
  AgentTabErrorCode,
  AgentTabEvent,
  AgentTabOp,
  AgentTabReply,
  AgentTabRequest,
  AgentTabState,
  PageFacts,
} from '@mlx-node/dashboard';

import { agentPartition, type AgentNavigation, type AgentPopup, classifyAgentNavigation } from '../window-policy.js';
import { type AgentActionVerb, blockReason, type Driver, type OpControl } from './driver.js';
import {
  ACTION_TARGET_MAX_CHARS,
  AGENT_TABS_MAX,
  ATTACH_WAIT_MS,
  EVENT_OWNERS_MAX,
  FOCUS_ANSWER_MS,
  KEY_NOTICE_GAP_MS,
  NOTICE_URL_MAX_CHARS,
  opBudgetMs,
} from './limits.js';

export interface AgentAction {
  verb: AgentActionVerb;
  /** A name, host, key or option; at most {@link ACTION_TARGET_MAX_CHARS} characters. */
  target: string | null;
}

/**
 * How the last step ended, as its reply to the agent says: `done` only for a step the page took; `unconfirmed` for one
 * whose input went with no answer that it took; `refused` for one MAIN or the page did not let go, or with nothing to
 * do; `failed` for one that broke.
 */
export type AgentOutcome = 'done' | 'refused' | 'unconfirmed' | 'failed';

/** The outcome of a step's reply; `acted`: its input went out. */
export function outcomeOf(reply: AgentTabReply, acted: boolean): AgentOutcome {
  if (reply.ok) return reply.page.stayed ? 'refused' : 'done';
  switch (reply.code) {
    case 'sent-stopped':
    case 'sent-taken-over':
      return 'unconfirmed';
    // Also the answer of a call aborted, or whose tab closed, after its input went.
    case 'timeout':
      return acted ? 'unconfirmed' : 'failed';
    case 'stopped':
      return acted ? 'unconfirmed' : 'refused';
    case 'no-tab':
      return acted ? 'unconfirmed' : 'failed';
    case 'failed':
    case 'load-failed':
    case 'hidden':
    case 'no-window':
      return 'failed';
    default:
      return 'refused';
  }
}

/** MAIN → SPA, on the `mlx:agent-tab` channel. */
export type AgentTabMessage =
  | { type: 'open'; ticket: string; conv: string; mode: 'chat' | 'work' }
  | { type: 'front'; ticket: string; conv: string }
  | {
      type: 'state';
      ticket: string;
      state: AgentTabState;
      action: AgentAction | null;
      busy: boolean;
      /** How `action` ended; null while it runs. */
      outcome: AgentOutcome | null;
    }
  | { type: 'close'; ticket: string }
  | {
      type: 'notice';
      ticket: string;
      notice: 'blocked' | 'key-blocked' | 'crashed';
      /** For display only: cut when long. */
      url: string | null;
      /** The address itself, the only one Peek may open: null when `url` was cut. */
      exact: string | null;
    }
  | { type: 'focus'; ticket: string; id: string }
  | { type: 'key-done'; ticket: string; id: string };

/** What the user does in the agent bar or the tab strip. */
export type UserAction = 'take-over' | 'hand-back' | 'stop' | 'close';

export function isUserAction(value: unknown): value is UserAction {
  return value === 'take-over' || value === 'hand-back' || value === 'stop' || value === 'close';
}

/** Who uses one tab, and in what state it is. */
export interface OwnerState {
  state: AgentTabState;
  /** Owners that used the tab and have not ended. */
  owners: Set<string>;
  /** Owners the user stopped, each with the `reason:` of its first stop; their calls answer `stopped` until they end. */
  stopped: Map<string, string | null>;
}

export function ownerState(): OwnerState {
  return { state: 'idle', owners: new Set(), stopped: new Map() };
}

/** `go` runs the call (`front`: its owner is new, so the SPA brings the tab forward); `held` waits for Hand back. */
export type Admission = { kind: 'go'; front: boolean } | { kind: 'stopped' } | { kind: 'held' };

/** A call of `owner` arrives. */
export function admit(s: OwnerState, owner: string): Admission {
  if (s.stopped.has(owner)) return { kind: 'stopped' };
  const known = s.owners.has(owner);
  s.owners.add(owner);
  if (s.state === 'user') return { kind: 'held' };
  s.state = 'driving';
  return { kind: 'go', front: !known };
}

/**
 * Stop in the agent bar (no reason) or the tab closed: every owner of the tab is stopped, and so is each owner whose
 * call waits for the tab (`queued`); the turns go on.
 */
export function stopAll(s: OwnerState, reason: string | null = null, queued: Iterable<string> = []): void {
  for (const owner of queued) s.owners.add(owner);
  for (const owner of s.owners) if (!s.stopped.has(owner)) s.stopped.set(owner, reason);
  s.state = 'stopped';
}

/** The state the owners give the tab when the user does not hold it. */
function ownersState(s: OwnerState): AgentTabState {
  for (const owner of s.owners) if (!s.stopped.has(owner)) return 'driving';
  return s.owners.size === 0 ? 'idle' : 'stopped';
}

/**
 * The owner waits (a paused run, which may run again): it leaves the owners and keeps its stop; no owner left is
 * `idle`, only stopped ones left is `stopped`; Take over stays while any owner is left.
 */
export function releaseOwner(s: OwnerState, owner: string): void {
  s.owners.delete(owner);
  if (s.owners.size === 0 || s.state !== 'user') s.state = ownersState(s);
}

/** The owner ended (turn, wake, run), or its session's key did: as {@link releaseOwner}, and its stop goes too. */
export function endOwner(s: OwnerState, owner: string): void {
  s.stopped.delete(owner);
  releaseOwner(s, owner);
}

export function takeOver(s: OwnerState): void {
  s.state = 'user';
}

export function handBack(s: OwnerState): void {
  if (s.state !== 'user') return;
  s.state = ownersState(s);
}

/** Who asked to attach with a ticket: the dashboard document whose `<webview>` asked, and the newest guest then. */
export interface AttachClaim {
  /** The load token of that document. */
  doc: string;
  /**
   * The highest guest id when it asked: the guest made for the ask has a higher one, and a guest made before, as for
   * an ask of a document a reload replaced, never binds.
   */
  floor: number;
}

/** The one agent tab waiting for its `<webview>` to attach. */
export interface PendingAttach {
  ticket: string;
  partition: string;
  conv: string;
  /** `will-attach-webview` took the ticket, good once; null before. */
  claim: AttachClaim | null;
}

/**
 * Pairs a new guest with the ticket that asked for it. `did-attach-webview` fires for every `<webview>`, user tabs
 * too, and carries nothing that names a ticket; the guest's session does, since each conversation has its own.
 */
export interface AttachQueue {
  pending(): PendingAttach | null;
  /** Starts waiting for `ticket`; false while another attach is pending. */
  begin(attach: Omit<PendingAttach, 'claim'>): boolean;
  /** `will-attach-webview` with this ticket: its partition, once; null for any other ticket. */
  take(ticket: string, claim: AttachClaim): string | null;
  /**
   * `did-attach-webview` of `guest`: the pending attach when the guest was made for its claim and is in its session,
   * else null and it keeps waiting.
   */
  pair(guest: number, inSession: (partition: string) => boolean): PendingAttach | null;
  /** Gives up the pending attach of `ticket`. */
  cancel(ticket: string): void;
}

export function createAttachQueue(): AttachQueue {
  let current: PendingAttach | null = null;
  return {
    pending: () => current,
    begin(attach) {
      if (current !== null) return false;
      current = { ...attach, claim: null };
      return true;
    },
    take(ticket, claim) {
      if (current === null || current.ticket !== ticket || current.claim !== null) return null;
      current.claim = claim;
      return current.partition;
    },
    pair(guest, inSession) {
      if (current === null || current.claim === null || guest <= current.claim.floor) return null;
      if (!inSession(current.partition)) return null;
      const paired = current;
      current = null;
      return paired;
    },
    cancel(ticket) {
      if (current !== null && current.ticket === ticket) current = null;
    },
  };
}

/** The tab LRU closes when a fifth is asked for: the least recently used one that is idle or stopped and not busy. */
export function pickEvictable<T extends { state: AgentTabState; usedAt: number; busy: boolean }>(
  tabs: readonly T[],
): T | null {
  let best: T | null = null;
  for (const tab of tabs) {
    if (tab.busy || (tab.state !== 'idle' && tab.state !== 'stopped')) continue;
    if (best === null || tab.usedAt < best.usedAt) best = tab;
  }
  return best;
}

/** The guest hooks the window code calls for one bound agent tab. */
export interface BoundTab {
  conv: string;
  ticket: string;
  /** This tab's number: new for each tab bound, never used again. Refs are good only on the tab they came from. */
  tab: number;
  mode(): 'chat' | 'work';
  /** The agent drives the tab now: user keys and the right-click menu are held back. */
  driving(): boolean;
  /** Calls `close` once the agent drives the tab; the function returned stops that. */
  whenDriven(close: () => void): () => void;
  /** A navigation the policy refused. */
  blocked(url: string, why: Exclude<AgentNavigation, 'allow'>): void;
  /** A pop-up: loaded here when the policy allowed it; a form that posts is refused. */
  window(url: string, popup: AgentPopup): void;
  download(file: string): void;
  /** A user key arrived while the agent drives. */
  keyBlocked(): void;
  crashed(): void;
  /** The guest is gone without a close from the SPA. */
  gone(): void;
  driver: Driver;
}

export interface AgentTabsHost {
  /** Whether a window can host agent tabs: `external` while it shows a paired computer. */
  window(): 'ok' | 'none' | 'external';
  send(message: AgentTabMessage): void;
  emit(event: AgentTabEvent): void;
  /** 32 lower-case hex, never used before. */
  ticket(): string;
  /** Drop the session's cookies, storage and cache; rejects when they could not be dropped. */
  clear(partition: string): Promise<void>;
}

export interface AgentTabs {
  /**
   * One op of the Control Panel. Always answers, `stopped` for an op the Control Panel aborted; `admitted` when the
   * request's owner is an owner of the conversation's tab as it answers.
   */
  call(id: string, request: AgentTabRequest): Promise<AgentTabAnswer>;
  abort(id: string): void;
  /** The Control Panel exited: in-flight ops end, every tab goes idle and stays for the next one. */
  childGone(): void;
  /** `will-attach-webview` for `agent:<ticket>`: the conversation's partition, once, or null. */
  takeTicket(ticket: string, claim: AttachClaim): string | null;
  /** The open of `ticket` waits for its `<webview>`, and none has asked to attach with it yet. */
  unclaimed(ticket: string): boolean;
  /** `did-attach-webview` of `guest`: binds it when it was made for the pending ticket's claim, in its session. */
  attach(
    guest: number,
    inSession: (partition: string) => boolean,
    bind: (pending: PendingAttach) => Driver,
  ): BoundTab | null;
  /**
   * The dashboard document `doc` is gone. An attach it claimed and never bound goes on with a fresh ticket, posted to
   * the next document: the guest it asked for went with it. With the window gone, the attach waiting ends now.
   */
  documentGone(doc: string): void;
  /** The window is destroyed: the attach waiting ends now, whether a document of it took the ticket or not. */
  windowGone(): void;
  /** The window switched to a paired computer: close every local tab and end any pending attach/waiters. */
  leaveWindow(): void;
  /** The work mode of the conversation that owns a partition, or null. */
  modeOf(partition: string): 'chat' | 'work' | null;
  userAction(ticket: string, action: UserAction): void;
  focusAnswer(ticket: string, id: string, ok: boolean): void;
  /** For a new Control Panel: a `state` event for each conversation whose stop generation is past 0. */
  snapshot(): AgentTabEvent[];
}

interface Turn {
  id: string;
  owner: string;
  acted: boolean;
  aborted: boolean;
  /** Wakes a pre-attach wait (`until`, `attachSlot`, `tab.attached`) immediately on abort or childGone. */
  wake: (() => void) | null;
}

interface Waiting {
  id: string;
  owner: string;
  go(): void;
  drop(reply: AgentTabReply): void;
}

interface Tab {
  conv: string;
  mode: 'chat' | 'work';
  partition: string;
  /** The live tab's ticket, pending or bound. */
  ticket: string | null;
  bound: BoundTab | null;
  owners: OwnerState;
  next: number;
  usedAt: number;
  busy: boolean;
  turn: Turn | null;
  waiting: Waiting[];
  action: AgentAction | null;
  outcome: AgentOutcome | null;
  focusWaits: Map<string, (ok: boolean) => void>;
  keyNoticeAt: number;
  attached: ((bound: boolean) => void) | null;
  /** Settles when the bound guest is destroyed. */
  guestGone: Promise<void> | null;
  /** Take overs so far: an op that a Take over crossed answers `user-control`, Hand back or not. */
  takeOvers: number;
  /** What closes once the agent drives the tab: its open right-click menus. */
  driven: Set<() => void>;
}

function cut(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

/** The SPA shows only a web address; a `file:` or `javascript:` one goes as null. */
function noticeUrl(url: string): { url: string | null; exact: string | null } {
  if (!url.startsWith('https://') && !url.startsWith('http://')) return { url: null, exact: null };
  return { url: cut(url, NOTICE_URL_MAX_CHARS), exact: url.length > NOTICE_URL_MAX_CHARS ? null : url };
}

function blankFacts(url: string): PageFacts {
  return {
    url,
    title: '',
    loading: false,
    newDocument: false,
    urlChanged: false,
    titleChanged: false,
    target: null,
    picked: null,
    pressed: null,
    stayed: false,
    events: [],
  };
}

/** The `reason:` of a call whose tab was closed; the host's `BROWSER_ERROR_REASONS.stopped` holds the same words. */
const TAB_CLOSED = 'the tab was closed';
/** The `reason:` of a ref op for a tab that is gone; the host's `TAB_REPLACED_REASON` holds the same words. */
const TAB_REPLACED = 'the tab was closed or replaced; take a new snapshot';

function fail(code: AgentTabErrorCode, reason: string | null = null): AgentTabReply {
  return { ok: false, code, reason, page: null, walk: null };
}

export function createAgentTabs(host: AgentTabsHost): AgentTabs {
  const tabs = new Map<string, Tab>();
  const attachQueue = createAttachQueue();
  const attachWaiters: Array<() => void> = [];
  const calls = new Map<string, Tab>();
  /** Abort callbacks for active `op: { kind: 'close' }` calls awaiting partition cleanup. */
  const closeAborts = new Map<string, () => void>();
  /** Sessions whose closed guest or data is not gone yet: no new guest joins them before. */
  const cleaning = new Map<string, Promise<void>>();
  /** Sessions whose data could not be cleared: no tab opens in them until a retry close clears them. */
  const dirty = new Set<string>();
  let focusSeq = 0;
  /** The number of the last tab bound. */
  let tabSeq = 0;
  /**
   * Each conversation's next ref, kept when its record goes: a new tab numbers its refs past every earlier tab's, so a
   * ref of an old list names nothing in it.
   */
  const nexts = new Map<string, number>();
  /** One real key at a time in the window: the SPA has one key guard, and a key goes to whatever has focus. */
  let keysFree: Promise<void> = Promise.resolve();
  /**
   * The key turn of each focus ask the SPA said yes to, and the ticket it went to. The SPA's key guard holds until the
   * `key-done` of its id, so every ask ends with one, also when its tab has closed since.
   */
  const keyHolds = new Map<string, { free: () => void; ticket: string }>();
  /**
   * By conversation, for the app's life (a closed tab's record goes, this stays): the stop generation, raised by each
   * Stop and close, and the reason of the last raise.
   */
  const gens = new Map<string, { gen: number; reason: string | null }>();

  function genOf(conv: string): number {
    return gens.get(conv)?.gen ?? 0;
  }

  function keyTurn(): Promise<() => void> {
    let free!: () => void;
    const mine = new Promise<void>((resolve) => {
      free = resolve;
    });
    const before = keysFree;
    keysFree = before.then(() => mine);
    return before.then(() => free);
  }

  function record(conv: string, mode: 'chat' | 'work'): Tab {
    let tab = tabs.get(conv);
    if (tab === undefined) {
      tab = {
        conv,
        mode,
        partition: agentPartition(conv),
        ticket: null,
        bound: null,
        owners: ownerState(),
        next: nexts.get(conv) ?? 1,
        usedAt: Date.now(),
        busy: false,
        turn: null,
        waiting: [],
        action: null,
        outcome: null,
        focusWaits: new Map(),
        keyNoticeAt: 0,
        attached: null,
        guestGone: null,
        takeOvers: 0,
        driven: new Set(),
      };
      tabs.set(conv, tab);
    }
    return tab;
  }

  function byTicket(ticket: string): Tab | null {
    for (const tab of tabs.values()) if (tab.ticket === ticket) return tab;
    return null;
  }

  function sendState(tab: Tab): void {
    if (tab.ticket === null) return;
    const busy = tab.turn !== null;
    host.send({
      type: 'state',
      ticket: tab.ticket,
      state: tab.owners.state,
      action: tab.action,
      busy,
      outcome: busy ? null : tab.outcome,
    });
  }

  function setState(tab: Tab, change: (s: OwnerState) => void): void {
    const before = tab.owners.state;
    change(tab.owners);
    if (tab.owners.state !== before) {
      host.emit({ conv: tab.conv, kind: 'state', state: tab.owners.state, gen: genOf(tab.conv) });
    }
    // What the page did before the user took the tab and while they had it is never told to the agent.
    if ((before === 'user') !== (tab.owners.state === 'user')) tab.bound?.driver.dropEvents();
    if (tab.owners.state === 'idle' || tab.owners.state === 'stopped') tab.bound?.driver.hideHighlight();
    tab.bound?.driver.agentDrives(tab.owners.state === 'driving');
    tab.bound?.driver.hurry();
    if (tab.owners.state === 'driving') {
      const closes = [...tab.driven];
      tab.driven.clear();
      for (const close of closes) close();
    }
    sendState(tab);
  }

  /** A record that holds a stop stays until that owner or its key ends. */
  function forgetIfEmpty(tab: Tab): void {
    const { owners, stopped } = tab.owners;
    if (tab.ticket === null && owners.size === 0 && stopped.size === 0 && !tab.busy && tab.waiting.length === 0) {
      tabs.delete(tab.conv);
    }
  }

  /** Clears the session once its old guest is destroyed: the guest's own requests could set cookies until then. */
  function clearAfter(partition: string, guestGone: Promise<void> | null): void {
    const before = cleaning.get(partition);
    const done = (async () => {
      await before;
      if (guestGone !== null) await guestGone;
      try {
        await host.clear(partition);
        dirty.delete(partition);
      } catch {
        dirty.add(partition);
      }
    })();
    cleaning.set(partition, done);
    void done.then(() => {
      if (cleaning.get(partition) === done) cleaning.delete(partition);
    });
  }

  /**
   * Stop or close: the generation goes up, so a call the Control Panel took before is refused when it arrives; the
   * owners of the calls waiting for the tab are stopped too, and those calls answer now. Returns the owners it stopped.
   */
  function stopTab(tab: Tab, reason: string | null): string[] {
    gens.set(tab.conv, { gen: genOf(tab.conv) + 1, reason });
    const queued = tab.waiting.splice(0);
    const owners = queued.map((waiting) => waiting.owner);
    setState(tab, (s) => stopAll(s, reason, owners));
    for (const waiting of queued) waiting.drop(fail('stopped', tab.owners.stopped.get(waiting.owner) ?? null));
    return [...tab.owners.owners].slice(0, EVENT_OWNERS_MAX);
  }

  /** Stop, drop the binding and the session's data. Returns true if it scheduled `clearAfter`. The record and its stopped owners stay unless `forget`. */
  function closeTab(tab: Tab, tellSpa: boolean, forget: boolean): boolean {
    const active = tab.ticket !== null || tab.turn !== null || tab.waiting.length > 0 || tab.owners.owners.size > 0;
    let scheduledClear = false;
    if (active) {
      const owners = stopTab(tab, TAB_CLOSED);
      const ticket = tab.ticket;
      if (ticket !== null) attachQueue.cancel(ticket);
      tab.attached?.(false);
      tab.attached = null;
      tab.ticket = null;
      tab.bound = null;
      tab.action = null;
      tab.outcome = null;
      for (const resolve of tab.focusWaits.values()) resolve(false);
      tab.focusWaits.clear();
      if (ticket !== null || tab.guestGone !== null) {
        clearAfter(tab.partition, tab.guestGone);
        scheduledClear = true;
      }
      tab.guestGone = null;
      if (ticket !== null && tellSpa) host.send({ type: 'close', ticket });
      host.emit({ conv: tab.conv, kind: 'closed', gen: genOf(tab.conv), owners });
    }
    if (forget) {
      setState(tab, (s) => {
        s.owners.clear();
        s.stopped.clear();
        s.state = 'idle';
      });
      if (!tab.busy && tab.waiting.length === 0) tabs.delete(tab.conv);
    }
    return scheduledClear;
  }

  /**
   * The tab's turn for one call: null once it has it, or the reply of a call dropped while it waited. At `deadline` a
   * call still waiting leaves the queue: nothing of it went to the page.
   */
  function acquire(tab: Tab, id: string, owner: string, deadline: number): Promise<AgentTabReply | null> {
    if (!tab.busy && tab.waiting.length === 0) {
      tab.busy = true;
      return Promise.resolve(null);
    }
    return new Promise((resolve) => {
      const waiting: Waiting = {
        id,
        owner,
        go: () => {
          clearTimeout(timer);
          resolve(null);
        },
        drop: (reply) => {
          clearTimeout(timer);
          resolve(reply);
        },
      };
      const timer = setTimeout(
        () => {
          const at = tab.waiting.indexOf(waiting);
          if (at !== -1) tab.waiting.splice(at, 1);
          resolve(fail('timeout'));
        },
        Math.max(0, deadline - Date.now()),
      );
      tab.waiting.push(waiting);
    });
  }

  function releaseTurn(tab: Tab): void {
    tab.turn = null;
    const next = tab.waiting.shift();
    if (next === undefined) {
      tab.busy = false;
      forgetIfEmpty(tab);
      return;
    }
    next.go();
  }

  /** True once the attach slot may be free; false at `deadline` or abort, when the wait leaves the queue. */
  function attachSlot(deadline: number, turn: Turn): Promise<boolean> {
    if (attachQueue.pending() === null) return Promise.resolve(true);
    if (turn.aborted) return Promise.resolve(false);
    return new Promise((resolve) => {
      let settled = false;
      const finish = (ok: boolean): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (turn.wake === wakeAbort) turn.wake = null;
        resolve(ok);
      };
      const woken = (): void => finish(true);
      const wakeAbort = (): void => {
        const at = attachWaiters.indexOf(woken);
        if (at !== -1) attachWaiters.splice(at, 1);
        finish(false);
      };
      const timer = setTimeout(
        () => {
          const at = attachWaiters.indexOf(woken);
          if (at !== -1) attachWaiters.splice(at, 1);
          finish(false);
        },
        Math.max(0, deadline - Date.now()),
      );
      turn.wake = wakeAbort;
      attachWaiters.push(woken);
    });
  }

  function attachDone(): void {
    const next = attachWaiters.shift();
    next?.();
  }

  function live(): Tab[] {
    return [...tabs.values()].filter((tab) => tab.ticket !== null);
  }

  /** The call's owner ended, was stopped or lost its tab to a close, or the Control Panel aborted the call. */
  function halted(tab: Tab, turn: Turn): boolean {
    return turn.aborted || tab.owners.stopped.has(turn.owner) || !tab.owners.owners.has(turn.owner);
  }

  /** The answer while the window cannot host an agent tab: it is gone or shows a paired computer. */
  function windowRefusal(): AgentTabReply | null {
    const where = host.window();
    if (where === 'none') return fail('no-window');
    if (where === 'external') return fail('no-window', 'the window shows another computer');
    return null;
  }

  /** Whether `wait` settled before `deadline` (and before `turn` aborted, if supplied). */
  function until(wait: Promise<void>, deadline: number, turn?: Turn): Promise<boolean> {
    if (turn?.aborted) return Promise.resolve(false);
    return new Promise((resolve) => {
      let settled = false;
      const finish = (ok: boolean): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (turn !== undefined && turn.wake === wakeAbort) turn.wake = null;
        resolve(ok);
      };
      const wakeAbort = (): void => finish(false);
      const timer = setTimeout(() => finish(false), Math.max(0, deadline - Date.now()));
      if (turn !== undefined) turn.wake = wakeAbort;
      void wait.then(() => finish(true));
    });
  }

  /** Opens a new agent tab for the conversation: an error reply, or its guest once bound, within the op's budget. */
  async function openTab(tab: Tab, turn: Turn, deadline: number): Promise<AgentTabReply | BoundTab> {
    /**
     * An open that gives up hands the attach slot it may have been woken for to the next one; one whose call was stopped
     * while it waited answers that.
     */
    const leave = (reply: AgentTabReply): AgentTabReply => {
      attachDone();
      return halted(tab, turn) ? fail('stopped') : reply;
    };
    for (;;) {
      if (dirty.has(tab.partition)) return leave(fail('failed', 'the tab did not start'));
      const clearing = cleaning.get(tab.partition);
      if (clearing !== undefined) {
        if (!(await until(clearing, deadline, turn))) return leave(fail('timeout'));
        continue;
      }
      if (attachQueue.pending() === null) break;
      // Not woken for the slot: nothing to hand on.
      if (!(await attachSlot(deadline, turn))) return halted(tab, turn) ? fail('stopped') : fail('timeout');
    }
    // No await from the count to the reservation: two opens that waited together must not both see room.
    if (turn.aborted || tab.owners.stopped.has(turn.owner) || !tab.owners.owners.has(turn.owner)) {
      return leave(fail('stopped'));
    }
    if (Date.now() >= deadline) return leave(fail('timeout'));
    const refused = windowRefusal();
    if (refused !== null) return leave(refused);
    const others = live().filter((other) => other !== tab);
    if (others.length >= AGENT_TABS_MAX) {
      const victim = pickEvictable(others.map((other) => ({ ...other, state: other.owners.state, tab: other })));
      if (victim === null) return leave(fail('failed', 'four agent tabs are busy'));
      closeTab(victim.tab, true, false);
    }
    const ticket = host.ticket();
    attachQueue.begin({ ticket, partition: tab.partition, conv: tab.conv });
    tab.ticket = ticket;
    const budgetFirst = deadline - Date.now() < ATTACH_WAIT_MS;
    const bound = await new Promise<boolean>((resolve) => {
      let settled = false;
      const finish = (ok: boolean): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        tab.attached = null;
        if (turn.wake === wakeAbort) turn.wake = null;
        resolve(ok);
      };
      const wakeAbort = (): void => finish(false);
      const timer = setTimeout(() => finish(false), Math.min(ATTACH_WAIT_MS, Math.max(0, deadline - Date.now())));
      tab.attached = finish;
      turn.wake = wakeAbort;
      host.send({ type: 'open', ticket, conv: tab.conv, mode: tab.mode });
      if (turn.aborted) finish(false);
    });
    tab.attached = null;
    if (!bound || tab.bound === null) {
      // The open's ticket, or the fresh one a reload of the dashboard gave it.
      const now = tab.ticket;
      attachQueue.cancel(now ?? ticket);
      attachDone();
      if (now !== null) {
        tab.ticket = null;
        host.send({ type: 'close', ticket: now });
      }
      // A close or Stop that came while the tab started is the answer, not the start it cut short.
      if (halted(tab, turn)) return fail('stopped');
      const refused = windowRefusal();
      if (refused !== null) return refused;
      return budgetFirst && Date.now() >= deadline ? fail('timeout') : fail('failed', 'the tab did not start');
    }
    attachDone();
    return tab.bound;
  }

  /**
   * Turns on the bound guest's CDP domains: `failed` when that failed, and the tab is closed; `stopped` when the call
   * was stopped or its tab closed first, whatever the setup did.
   */
  function setUp(tab: Tab, turn: Turn, bound: BoundTab): Promise<'on' | 'failed' | 'stopped'> {
    return bound.driver.start().then(
      () => (halted(tab, turn) ? 'stopped' : 'on'),
      () => {
        const stopped = halted(tab, turn);
        if (tab.bound === bound) closeTab(tab, true, false);
        return stopped ? 'stopped' : 'failed';
      },
    );
  }

  function control(tab: Tab, turn: Turn, deadline: number): OpControl {
    const takeOvers = tab.takeOvers;
    const gate = (): 'stopped' | 'user-control' | null => {
      if (turn.aborted || tab.owners.stopped.has(turn.owner) || !tab.owners.owners.has(turn.owner)) return 'stopped';
      if (tab.bound === null) return 'stopped';
      return tab.owners.state === 'user' || tab.takeOvers !== takeOvers ? 'user-control' : null;
    };
    return {
      gate,
      acted() {
        turn.acted = true;
      },
      hurried() {
        return gate() !== null;
      },
      action(verb, target) {
        tab.action = { verb, target: target === null || target === '' ? null : cut(target, ACTION_TARGET_MAX_CHARS) };
        tab.outcome = null;
        sendState(tab);
      },
      async focus() {
        const free = await keyTurn();
        const ticket = tab.ticket;
        // The wait for another tab's key may have outlived this op's control or budget: no focus moves for it then.
        if (ticket === null || gate() !== null || Date.now() >= deadline) {
          free();
          return null;
        }
        focusSeq += 1;
        const id = `f-${focusSeq}`;
        const ok = await new Promise<boolean>((resolve) => {
          const timer = setTimeout(() => {
            tab.focusWaits.delete(id);
            resolve(false);
          }, FOCUS_ANSWER_MS);
          tab.focusWaits.set(id, (answer) => {
            clearTimeout(timer);
            tab.focusWaits.delete(id);
            resolve(answer);
          });
          host.send({ type: 'focus', ticket, id });
        });
        if (!ok) {
          // An answer past the wait, or one for a tab that closed, may have turned the guard on.
          host.send({ type: 'key-done', ticket, id });
          free();
          return null;
        }
        keyHolds.set(id, { free, ticket });
        return id;
      },
      keyDone(id) {
        const hold = keyHolds.get(id);
        if (hold === undefined) return;
        keyHolds.delete(id);
        host.send({ type: 'key-done', ticket: hold.ticket, id });
        hold.free();
      },
      deadline,
      next: tab.next,
    };
  }

  /**
   * The op under its budget. Past it the reply is the driver's `overdue` answer; `done` settles when the op itself has
   * wound down, and the next op of the tab waits for that.
   */
  function runOp(
    tab: Tab,
    turn: Turn,
    op: AgentTabOp,
    deadline: number,
  ): { reply: Promise<AgentTabReply>; done: Promise<void> } {
    const bound = tab.bound;
    if (bound === null) return { reply: Promise.resolve(fail('no-tab')), done: Promise.resolve() };
    const ctl = control(tab, turn, deadline);
    const running = bound.driver.run(op, ctl).finally(() => {
      tab.next = Math.max(tab.next, ctl.next);
      nexts.set(tab.conv, tab.next);
    });
    let timer: ReturnType<typeof setTimeout> | null = null;
    const late = new Promise<AgentTabReply>((resolve) => {
      timer = setTimeout(() => resolve(bound.driver.overdue(ctl)), Math.max(0, deadline - Date.now()));
    });
    const reply = Promise.race([running, late]).finally(() => {
      if (timer !== null) clearTimeout(timer);
    });
    return {
      reply,
      done: running.then(
        () => undefined,
        () => undefined,
      ),
    };
  }

  /**
   * A call its owner's stop ended says why: `the tab was closed`, or nothing for Stop. `ran.tab` is set to the tab the
   * op runs on.
   */
  async function run(id: string, request: AgentTabRequest, ran: { tab: number | null }): Promise<AgentTabReply> {
    const reply = await runCall(id, request, ran);
    if (reply.ok || reply.code !== 'stopped' || reply.reason !== null) return reply;
    const reason = tabs.get(request.conv)?.owners.stopped.get(request.owner) ?? null;
    return reason === null ? reply : { ...reply, reason };
  }

  async function runCall(id: string, request: AgentTabRequest, ran: { tab: number | null }): Promise<AgentTabReply> {
    const { conv, owner, op } = request;
    const existing = tabs.get(conv);
    if (op.kind === 'release' || op.kind === 'end') {
      if (existing === undefined)
        return { ok: true, page: blankFacts('about:blank'), walk: null, read: null, image: null };
      setState(existing, (s) => (op.kind === 'end' ? endOwner : releaseOwner)(s, owner));
      forgetIfEmpty(existing);
      return { ok: true, page: blankFacts('about:blank'), walk: null, read: null, image: null };
    }
    if (op.kind === 'close') {
      const partition = agentPartition(conv);
      const deadline = Date.now() + opBudgetMs(op);
      const attempted = existing !== undefined && closeTab(existing, true, true);
      if (!attempted && !cleaning.has(partition) && dirty.has(partition)) {
        clearAfter(partition, null);
      }
      const pendingClear = cleaning.get(partition);
      if (pendingClear !== undefined) {
        const outcome = await new Promise<'done' | 'timeout' | 'aborted'>((resolve) => {
          let settled = false;
          const finish = (result: 'done' | 'timeout' | 'aborted'): void => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            closeAborts.delete(id);
            resolve(result);
          };
          const timer = setTimeout(() => finish('timeout'), Math.max(0, deadline - Date.now()));
          closeAborts.set(id, () => finish('aborted'));
          void pendingClear.then(() => finish('done'));
        });
        if (outcome === 'aborted') return fail('stopped');
        if (outcome === 'timeout') return fail('timeout');
      }
      if (dirty.has(partition)) return fail('failed');
      return { ok: true, page: blankFacts('about:blank'), walk: null, read: null, image: null };
    }
    const raised = gens.get(conv);
    if (raised !== undefined && request.gen < raised.gen) return fail('stopped', raised.reason);
    const refused = windowRefusal();
    if (refused !== null) return refused;
    if (existing === undefined && op.kind !== 'open') return fail('no-tab');
    const tab = record(conv, request.mode);
    tab.mode = request.mode;
    calls.set(id, tab);
    const deadline = Date.now() + opBudgetMs(op);
    const dropped = await acquire(tab, id, owner, deadline);
    if (dropped !== null) {
      calls.delete(id);
      forgetIfEmpty(tab);
      return dropped;
    }
    const turn: Turn = { id, owner, acted: false, aborted: false, wake: null };
    tab.turn = turn;
    let done: Promise<void> = Promise.resolve();
    try {
      if (tab.owners.stopped.has(owner)) return fail('stopped');
      // The window may have gone, or turned to a paired computer, while the call waited for the tab.
      const away = windowRefusal();
      if (away !== null) return away;
      if (tab.ticket === null && op.kind !== 'open') return fail('no-tab');
      // A ref is good only on the tab whose list it came from, a press on the tab it was allowed on: nothing goes to
      // another tab.
      if ((op.kind === 'click' || op.kind === 'type' || op.kind === 'press') && op.tab !== tab.bound?.tab) {
        return fail('page-changed', TAB_REPLACED);
      }
      if (op.kind === 'open') {
        const verdict = classifyAgentNavigation(op.url, tab.mode);
        if (verdict !== 'allow') {
          if (tab.ticket !== null) {
            host.send({ type: 'notice', ticket: tab.ticket, notice: 'blocked', ...noticeUrl(op.url) });
          }
          return fail('blocked', blockReason(verdict));
        }
      }
      // The turn may come at the deadline: the call takes no owner and sends nothing then.
      if (Date.now() >= deadline) return fail('timeout');
      const admission = admitAndTell(tab, owner);
      if (admission.kind === 'stopped') return fail('stopped');
      if (admission.kind === 'held') return fail('user-control');
      tab.usedAt = Date.now();
      if (tab.ticket === null) {
        const opened = await openTab(tab, turn, deadline);
        if ('ok' in opened) return opened;
        const setup = setUp(tab, turn, opened);
        // Past the budget the reply goes, and the tab's next op waits for the setup to end.
        done = setup.then(() => undefined);
        if (!(await until(done, deadline, turn))) return fail(halted(tab, turn) ? 'stopped' : 'timeout');
        const set = await setup;
        if (set === 'stopped') return fail('stopped');
        if (set === 'failed') return fail('failed', 'the tab did not start');
        const gone = windowRefusal();
        if (gone !== null) return gone;
        if (tab.ticket !== null) host.send({ type: 'front', ticket: tab.ticket, conv });
      } else if (admission.front) {
        host.send({ type: 'front', ticket: tab.ticket, conv });
      }
      if (turn.aborted) return fail('stopped');
      if (Date.now() >= deadline) return fail(halted(tab, turn) ? 'stopped' : 'timeout');
      sendState(tab);
      ran.tab = tab.bound?.tab ?? null;
      const shown = tab.action;
      const started = runOp(tab, turn, op, deadline);
      done = started.done;
      const reply = await started.reply;
      let answer = reply;
      if (turn.aborted) {
        if (!reply.ok && (reply.code === 'sent-stopped' || reply.code === 'sent-taken-over')) {
          answer = reply;
        } else {
          answer = fail(turn.acted ? 'sent-stopped' : 'stopped');
        }
      } else if (!reply.ok && (reply.code === 'failed' || reply.code === 'timeout') && tab.bound === null) {
        answer = fail(tab.owners.stopped.has(owner) ? (turn.acted ? 'sent-stopped' : 'stopped') : 'no-tab');
      }
      // Told to the agent bar once the op has wound down, beside the step it named; an op that ended before it named
      // one (a crashed page) leaves the last step's outcome.
      if (tab.action !== shown) tab.outcome = outcomeOf(answer, turn.acted);
      return answer;
    } finally {
      calls.delete(id);
      void done.then(() => {
        releaseTurn(tab);
        sendState(tab);
      });
    }
  }

  function admitAndTell(tab: Tab, owner: string): Admission {
    let admission: Admission = { kind: 'go', front: false };
    setState(tab, (s) => {
      admission = admit(s, owner);
    });
    return admission;
  }

  return {
    call(id, request) {
      const ran: { tab: number | null } = { tab: null };
      return run(id, request, ran)
        .catch(() => fail('failed'))
        .then((reply) => ({
          reply,
          admitted: tabs.get(request.conv)?.owners.owners.has(request.owner) === true,
          tab: ran.tab,
        }));
    },
    abort(id) {
      const closeAbort = closeAborts.get(id);
      if (closeAbort !== undefined) {
        closeAborts.delete(id);
        closeAbort();
        return;
      }
      const tab = calls.get(id);
      if (tab === undefined) return;
      if (tab.turn !== null && tab.turn.id === id) {
        tab.turn.aborted = true;
        tab.turn.wake?.();
        tab.bound?.driver.hurry();
        return;
      }
      const at = tab.waiting.findIndex((waiting) => waiting.id === id);
      if (at !== -1) {
        const [waiting] = tab.waiting.splice(at, 1);
        waiting!.drop(fail('stopped'));
      }
    },
    childGone() {
      for (const abortClose of closeAborts.values()) abortClose();
      closeAborts.clear();
      for (const tab of tabs.values()) {
        if (tab.turn !== null) {
          tab.turn.aborted = true;
          tab.turn.wake?.();
        }
        for (const waiting of tab.waiting.splice(0)) waiting.drop(fail('stopped'));
        setState(tab, (s) => {
          s.owners.clear();
          s.stopped.clear();
          s.state = 'idle';
        });
        forgetIfEmpty(tab);
      }
    },
    takeTicket(ticket, claim) {
      return attachQueue.take(ticket, claim);
    },
    unclaimed(ticket) {
      const pending = attachQueue.pending();
      return pending !== null && pending.ticket === ticket && pending.claim === null;
    },
    documentGone(doc) {
      const pending = attachQueue.pending();
      const tab = pending === null ? undefined : tabs.get(pending.conv);
      if (pending === null || tab === undefined || tab.ticket !== pending.ticket) return;
      // No next document takes the open while the window is gone or shows a paired computer.
      if (host.window() !== 'ok') {
        tab.attached?.(false);
        return;
      }
      if (pending.claim === null || pending.claim.doc !== doc) return;
      attachQueue.cancel(pending.ticket);
      const ticket = host.ticket();
      attachQueue.begin({ ticket, partition: pending.partition, conv: pending.conv });
      tab.ticket = ticket;
      host.send({ type: 'open', ticket, conv: tab.conv, mode: tab.mode });
    },
    windowGone() {
      const pending = attachQueue.pending();
      const tab = pending === null ? undefined : tabs.get(pending.conv);
      if (pending === null || tab === undefined || tab.ticket !== pending.ticket) return;
      tab.attached?.(false);
    },
    leaveWindow() {
      for (const tab of tabs.values()) {
        if (tab.ticket !== null) {
          closeTab(tab, true, false);
        } else if (tab.turn !== null || tab.waiting.length > 0) {
          if (tab.turn !== null) tab.turn.aborted = true;
          const owners = stopTab(tab, TAB_CLOSED);
          tab.turn?.wake?.();
          host.emit({ conv: tab.conv, kind: 'closed', gen: genOf(tab.conv), owners });
        }
      }
      const pending = attachQueue.pending();
      if (pending !== null) attachQueue.cancel(pending.ticket);
      while (attachWaiters.length > 0) attachDone();
    },
    attach(guest, inSession, bind) {
      const pending = attachQueue.pair(guest, inSession);
      if (pending === null) return null;
      const tab = tabs.get(pending.conv);
      if (tab === undefined || tab.ticket !== pending.ticket) return null;
      const driver = bind(pending);
      driver.agentDrives(tab.owners.state === 'driving');
      let destroyed!: () => void;
      const guestGone = new Promise<void>((resolve) => {
        destroyed = resolve;
      });
      tabSeq += 1;
      const bound: BoundTab = {
        conv: tab.conv,
        ticket: pending.ticket,
        tab: tabSeq,
        mode: () => tab.mode,
        driving: () => tab.bound === bound && tab.owners.state === 'driving',
        whenDriven(close) {
          if (tab.bound !== bound) return () => undefined;
          tab.driven.add(close);
          return () => {
            tab.driven.delete(close);
          };
        },
        blocked(url, why) {
          if (tab.bound !== bound) return;
          driver.blocked(url, why);
          host.send({ type: 'notice', ticket: bound.ticket, notice: 'blocked', ...noticeUrl(url) });
        },
        window(url, popup) {
          if (tab.bound !== bound || tab.owners.state === 'user') return;
          const short = cut(url, NOTICE_URL_MAX_CHARS);
          driver.event(
            popup === 'form'
              ? { kind: 'form-window', url: short }
              : { kind: 'window', url: short, opened: popup === 'load' },
          );
        },
        download(file) {
          if (tab.bound !== bound || tab.owners.state === 'user') return;
          driver.event({ kind: 'download', file: cut(file, 200) });
        },
        keyBlocked() {
          if (tab.bound !== bound) return;
          const now = Date.now();
          if (now - tab.keyNoticeAt < KEY_NOTICE_GAP_MS) return;
          tab.keyNoticeAt = now;
          host.send({ type: 'notice', ticket: bound.ticket, notice: 'key-blocked', url: null, exact: null });
        },
        crashed() {
          if (tab.bound !== bound) return;
          driver.crashed();
          host.send({ type: 'notice', ticket: bound.ticket, notice: 'crashed', url: null, exact: null });
        },
        gone() {
          destroyed();
          if (tab.bound === bound) closeTab(tab, false, false);
        },
        driver,
      };
      tab.bound = bound;
      tab.guestGone = guestGone;
      tab.attached?.(true);
      return bound;
    },
    modeOf(partition) {
      for (const tab of tabs.values()) if (tab.partition === partition) return tab.mode;
      return null;
    },
    userAction(ticket, action) {
      const tab = byTicket(ticket);
      if (tab === null) return;
      switch (action) {
        case 'stop': {
          const owners = stopTab(tab, null);
          host.emit({ conv: tab.conv, kind: 'stop', gen: genOf(tab.conv), owners });
          return;
        }
        case 'take-over':
          tab.takeOvers += 1;
          setState(tab, takeOver);
          return;
        case 'hand-back':
          setState(tab, handBack);
          return;
        case 'close':
          closeTab(tab, false, false);
          return;
      }
    },
    focusAnswer(ticket, id, ok) {
      const tab = byTicket(ticket);
      tab?.focusWaits.get(id)?.(ok);
    },
    snapshot() {
      return [...gens].map(([conv, { gen }]): AgentTabEvent => ({
        conv,
        kind: 'state',
        state: tabs.get(conv)?.owners.state ?? 'idle',
        gen,
      }));
    },
  };
}
