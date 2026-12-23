/**
 * The browser as the agent hosts see it: the broker socket `mlx_browser` asks, the calls it lets through run against
 * MAIN's agent tabs (`BrowserControl`, the desktop app's only), and MAIN's raw replies come back as the result text.
 * MAIN owns the tab state (driving, user, stopped, idle); this service follows its events: a call MAIN answers
 * `user-control` (the user took the tab over) waits here until Hand back re-sends it, Stop or close ends it
 * (`stopped`), its owner ends, or 10 minutes pass (`taken-over`). Per conversation it keeps the last list (for the
 * next `changed:`), the names of the refs its texts showed (for `did:` lines, cards and a click's or type's `seen`),
 * the tab they came from (for a click, type or press grant) and the page address (for a card's origin).
 */

import { readRef, type BrowserCall } from '../browser/args.js';
import type { BrokerReply } from '../browser/broker-wire.js';
import {
  BROKER_WAIT_EXTRA_MS,
  OP_BUDGET_MS,
  TAKE_OVER_WAIT_MS,
  type AgentTabAnswer,
  type AgentTabEvent,
  type AgentTabOp,
  type AgentTabReply,
  type AgentTabRequest,
  type AgentTabState,
  type BrowserControl,
  type RefSeen,
  type Walk,
} from '../browser/main-wire.js';
import {
  BROWSER_ERROR_REASONS,
  ERROR_PAGE_CODES,
  formatErrorText,
  SENT_CODES,
  TAB_CLOSED_REASON,
  TAB_REPLACED_REASON,
  type BrowserErrorCode,
} from '../browser/result-text.js';
import type { ListedMode } from '../types.js';
import { BrowserBroker, endedReply, type BrowserGrant, type BrowserJob, type CancelCallsOptions } from './broker.js';
import {
  didFor,
  errorText,
  isWebUrl,
  ledgerAdds,
  listMaxBytes,
  pageText,
  readText,
  shotText,
  type LedgerAdd,
  type RefInfo,
} from './format.js';
import { readAgentTabAnswer } from './reply.js';

/** Ref names kept per conversation (the refs of one document); past it only the newest text's stay. */
export const REFS_KEPT_MAX = 10_000;
/** How long the service waits for MAIN to confirm whether an aborted acting op had already sent input. */
export const ABORT_SETTLE_WAIT_MS = 4_000;

/** What the service asks of the agent hosts, each by session key. */
export interface BrowserHooks {
  /** The live session of a key: its conversation id, and whether its current model takes images. Null: none. */
  session(key: string): { conv: string; images: boolean } | null;
  /** `browser_open` of an address not on this computer: the session's address ledger allows it. */
  allowsOpen(key: string, url: string): boolean;
  /** A result text showed this page address whole, or held this read part ({@link ledgerAdds}): it joins the ledger. */
  ledgerAdd(key: string, add: LedgerAdd): void;
  /**
   * A call of `owner` waits on the user (Take over) from `on: true` until `on: false`; a Chat turn's time cap pauses
   * meanwhile. The `false` of a wait its owner's end cut short comes right after {@link BrowserService.ownerEnded}.
   */
  holdCap(key: string, owner: string, on: boolean): void;
  /**
   * The agent-bar Stop or the tab's close stopped `owner` until it ends. A request still on its card has no booking
   * here: the host closes those cards with no grant and gives the owner's new requests none.
   */
  stopped?(key: string, owner: string, reason?: string | null): void;
  /** MAIN closed the conversation's tab: no ref of it is good any more, on a card or anywhere. */
  tabClosed?(conv: string): void;
  /** A screenshot was captured for `toolCallId`; awaited before returning the reply to `mlx_browser`. */
  screenshot?(conv: string, toolCallId: string, image: { mimeType: string; data: string }): void | Promise<void>;
}

/** What the agent hosts need from the browser. Every member but `fresh` and `close` reads or changes memory only. */
export interface BrowserSource {
  /** The socket path or pipe `mlx_browser` asks; '' until it is listening. */
  readonly endpoint: string;
  /** Before a session starts or loads: the endpoint is up (bounded, never throws). */
  fresh(): Promise<void>;
  /** A new key for one session of `mode` (its `mlx_browser` env), or null while the endpoint is down. */
  issueKey(mode: ListedMode): string | null;
  /** The session's `mlx_browser` is gone: its key runs nothing more. */
  revokeKey(key: string | null): void;
  /**
   * One allow: the call whose frame names `grant.toolCallId` may run once, when it is `grant.tool` with signature
   * `grant.sig` (`callSignature`).
   */
  grant(key: string, grant: BrowserGrant): boolean;
  /**
   * The owner (turn, wake or run) ended: its waiting and running calls end `stopped`, its grants, step count and stop
   * go, and MAIN drops it and its stop (the tab goes idle when no owner is left).
   */
  ownerEnded(key: string | null, owner: string): void;
  /**
   * Marks `owner` stopped until it ends (e.g. propagating agent-bar Stop or tab close to live/newly-spawned helpers):
   * every call it makes answers `stopped` with `reason` at the broker without reaching MAIN.
   */
  stopOwner?(key: string | null, owner: string, reason?: string | null): void;
  /**
   * A request to end the owner that may be refused (a run's or helper's Stop): its waiting and running calls end
   * `stopped`; its grants, step count and stop stay, and MAIN keeps it, until {@link ownerEnded}, unless `opts` drops
   * unused grants or pauses it while stopping.
   */
  cancelCalls(key: string | null, owner: string, opts?: CancelCallsOptions): void;
  /**
   * The owner stopped running but may run again (a paused, failed or cancelled run, which the agent can resume): its
   * waiting and running calls end `stopped` and MAIN drops it from the tab; its grants, step count and stop stay until
   * {@link ownerEnded}, here and at MAIN. Until {@link ownerResumes} or its end, a call it books answers `stopped`.
   */
  ownerWaits(key: string | null, owner: string): void;
  /** The owner that waited runs again (its run is active again): its new calls may run. Its stop stays. */
  ownerResumes(key: string | null, owner: string): void;
  /**
   * The conversation was deleted or rewound: its tab closes and its data is cleared. Resolves `true` once MAIN
   * confirms the close, or `false` if MAIN did not confirm (arming a barrier before any later browser op).
   */
  closeTab(conv: string): Promise<boolean> | Promise<void> | void;
  /** The origin of the page the conversation's tab showed last (a card's site), or null. */
  pageOrigin(conv: string): string | null;
  /**
   * The role and name of a ref (`e12`) of the conversation's current page as a result text last showed it (a list line
   * or a covered reason), or null when none did.
   */
  describeRef(conv: string, ref: string): RefInfo | null;
  /**
   * The agent tab the conversation's refs came from, or null: a click, type or press grant names it, and MAIN checks it.
   */
  refTab(conv: string): number | null;
  /** Redaction needles: the live keys. */
  secretNeedles(): string[];
}

export interface BrowserServiceOptions {
  /** The 0700 folder of the local socket. */
  dir: string;
  control: BrowserControl;
  platform?: NodeJS.Platform;
}

interface TabView {
  mode: ListedMode;
  walk: Walk | null;
  /** The walk the last list with no `find` counted its new items from; a snapshot past offset 0 counts from it too. */
  newSince: Walk | null;
  refs: Map<number, RefInfo>;
  /** The agent tab {@link refs} came from. */
  tab: number | null;
  url: string | null;
  state: AgentTabState | null;
  /** Counts state events, so a wait knows whether the tab moved after its call was sent. */
  stateSeq: number;
}

type HoldEnd = 'resend' | 'stopped' | 'closed' | 'taken-over' | 'aborted';

interface Hold {
  conv: string;
  end(how: HoldEnd): void;
}

type Sent =
  | { kind: 'reply'; reply: AgentTabReply; admitted: boolean; tab: number | null }
  | { kind: 'lost' }
  | { kind: 'aborted'; timedOut?: true };

/** Where an owner sent ops: a conversation, and the mode of its key. */
interface Target {
  conv: string;
  mode: ListedMode;
}

/**
 * An owner that sent ops for a conversation. `admitted`: MAIN answered that it holds it as an owner of the tab;
 * `sending`: the stop generation of each of its ops MAIN has not answered, on the way or never answered (lost, or
 * ended by the Control Panel with no answer of MAIN), each of which MAIN may have admitted it with unless a Stop came
 * past that generation. An op aborted or timed out here stays until MAIN's answer to it comes.
 */
interface Use extends Target {
  admitted: boolean;
  sending: number[];
}

const NO_HOOKS: BrowserHooks = {
  session: () => null,
  allowsOpen: () => false,
  ledgerAdd: () => {},
  holdCap: () => {},
};

function lost(): BrokerReply {
  return { text: formatErrorText('browser-error', 'the browser stopped answering'), image: null };
}

function textReply(text: string): BrokerReply {
  return { text, image: null };
}

function refNumber(ref: string): number {
  return Number(ref.slice(1));
}

/**
 * The op of a call; null for an act with no origin (no page was known when it was allowed), or a click, type or press
 * with no tab (no list of the page was known). A click or type carries `seen`, its ref as its grant names it.
 */
export function opOf(
  call: BrowserCall,
  origin: string | null,
  tab: number | null,
  seen: RefSeen | null,
): AgentTabOp | null {
  switch (call.tool) {
    case 'browser_open':
      return { kind: 'open', url: call.url };
    case 'browser_snapshot':
      return { kind: 'snapshot' };
    case 'browser_read':
      return { kind: 'read' };
    case 'browser_screenshot':
      return { kind: 'screenshot' };
    case 'browser_scroll':
      return { kind: 'scroll', direction: call.direction };
    case 'browser_back':
      return { kind: 'back' };
    case 'browser_click':
      return origin === null || tab === null ? null : { kind: 'click', ref: refNumber(call.ref), origin, tab, seen };
    case 'browser_type':
      return origin === null || tab === null
        ? null
        : { kind: 'type', ref: refNumber(call.ref), text: call.text, press: call.press, origin, tab, seen };
    case 'browser_press':
      return origin === null || tab === null ? null : { kind: 'press', key: call.key, origin, tab };
  }
}

/** MAIN's budget for an op. */
export function opBudget(op: AgentTabOp): number {
  switch (op.kind) {
    case 'open':
      return OP_BUDGET_MS.open;
    case 'click':
    case 'type':
    case 'press':
    case 'scroll':
    case 'back':
      return OP_BUDGET_MS.act;
    case 'snapshot':
    case 'read':
    case 'screenshot':
      return OP_BUDGET_MS.look;
    case 'release':
    case 'end':
      return OP_BUDGET_MS.release;
    case 'close':
      return OP_BUDGET_MS.close;
  }
}

/** Whether `op` can send input or navigate a page, so an abort must confirm `stopped` vs `sent-stopped`. */
function mayAct(op: AgentTabOp): boolean {
  switch (op.kind) {
    case 'open':
    case 'click':
    case 'type':
    case 'press':
    case 'scroll':
    case 'back':
      return true;
    case 'snapshot':
    case 'read':
    case 'screenshot':
    case 'release':
    case 'end':
    case 'close':
      return false;
  }
}

export class BrowserService implements BrowserSource {
  private readonly control: BrowserControl;
  private readonly broker: BrowserBroker;
  private hooks: BrowserHooks = NO_HOOKS;
  private readonly tabs = new Map<string, TabView>();
  private readonly holds = new Set<Hold>();
  /** By key, then owner: the conversation (and mode) an owner sent ops for, until it ends or waits. */
  private readonly used = new Map<string, Map<string, Use>>();
  /** By key, then owner: each owner that sent ops, until it ends or its key does; MAIN may hold a stop of it. */
  private readonly owners = new Map<string, Map<string, Target>>();
  /** By conversation: the stop generation MAIN's events told last. */
  private readonly gens = new Map<string, number>();
  /** Conversations whose tab close was requested but not yet confirmed by MAIN. */
  private readonly pendingClose = new Map<string, { mode: ListedMode; seq: number }>();
  private readonly unsubscribe: () => void;
  private readonly closing = new AbortController();
  private seq = 0;
  private closeSeq = 0;
  private closed = false;

  constructor(options: BrowserServiceOptions) {
    this.control = options.control;
    this.broker = new BrowserBroker({
      dir: options.dir,
      platform: options.platform,
      session: (key) => this.hooks.session(key),
      allowsOpen: (key, url) => this.hooks.allowsOpen(key, url),
      gen: (conv) => this.genOf(conv),
      run: (job, signal, hard) => this.run(job, signal, hard),
    });
    this.unsubscribe = options.control.onEvent((event) => this.onEvent(event));
  }

  attach(hooks: BrowserHooks): void {
    this.hooks = hooks;
  }

  get endpoint(): string {
    return this.broker.endpoint ?? '';
  }

  async fresh(): Promise<void> {
    await this.broker.listen();
  }

  issueKey(mode: ListedMode): string | null {
    return this.broker.issue(mode);
  }

  revokeKey(key: string | null): void {
    if (key === null) return;
    this.broker.revoke(key);
    this.used.delete(key);
    const byOwner = this.owners.get(key);
    if (byOwner === undefined) return;
    this.owners.delete(key);
    for (const [owner, at] of byOwner) this.end(at, owner);
  }

  grant(key: string, grant: BrowserGrant): boolean {
    return this.broker.grant(key, grant);
  }

  ownerEnded(key: string | null, owner: string): void {
    if (key === null) return;
    this.broker.endOwner(key, owner);
    const used = this.used.get(key);
    if (used?.delete(owner) === true && used.size === 0) this.used.delete(key);
    const byOwner = this.owners.get(key);
    const at = byOwner?.get(owner);
    if (byOwner === undefined || at === undefined) return;
    byOwner.delete(owner);
    if (byOwner.size === 0) this.owners.delete(key);
    this.end(at, owner);
  }

  stopOwner(key: string | null, owner: string, reason: string | null = null): void {
    if (key !== null) this.broker.stopOwner(key, owner, reason);
  }

  cancelCalls(key: string | null, owner: string, opts?: CancelCallsOptions): void {
    if (key !== null) this.broker.cancelCalls(key, owner, opts);
  }

  ownerWaits(key: string | null, owner: string): void {
    if (key === null) return;
    this.broker.pauseOwner(key, owner);
    this.releaseUse(key, owner);
  }

  ownerResumes(key: string | null, owner: string): void {
    if (key !== null) this.broker.resumeOwner(key, owner);
  }

  /** MAIN drops `owner` of `key` from the tab it used, if it used one. */
  private releaseUse(key: string, owner: string): void {
    const byOwner = this.used.get(key);
    const use = byOwner?.get(owner);
    if (byOwner === undefined || use === undefined) return;
    byOwner.delete(owner);
    if (byOwner.size === 0) this.used.delete(key);
    this.release(use.conv, use.mode, owner);
  }

  async closeTab(conv: string): Promise<boolean> {
    const mode = this.tabs.get(conv)?.mode ?? this.pendingClose.get(conv)?.mode ?? 'chat';
    const seq = ++this.closeSeq;
    this.endHolds(conv, 'closed');
    this.stopOwnersOf(conv, this.genOf(conv), TAB_CLOSED_REASON);
    this.tabs.delete(conv);
    this.pendingClose.set(conv, { mode, seq });
    if (this.closed) return false;
    const sent = await this.send(
      { conv, mode, owner: 'none', gen: this.genOf(conv), op: { kind: 'close' } },
      new AbortController().signal,
    );
    if (sent.kind === 'reply' && sent.reply.ok) {
      if (this.pendingClose.get(conv)?.seq === seq) this.pendingClose.delete(conv);
      return true;
    }
    return false;
  }

  pageOrigin(conv: string): string | null {
    const url = this.tabs.get(conv)?.url ?? null;
    if (url === null) return null;
    try {
      return new URL(url).origin;
    } catch {
      return null;
    }
  }

  describeRef(conv: string, ref: string): RefInfo | null {
    const canonical = readRef(ref);
    if (canonical === null) return null;
    return this.tabs.get(conv)?.refs.get(refNumber(canonical)) ?? null;
  }

  refTab(conv: string): number | null {
    return this.tabs.get(conv)?.tab ?? null;
  }

  secretNeedles(): string[] {
    return this.broker.liveKeys();
  }

  /** Quit: every call ends, the endpoint goes, and MAIN's events are no longer heard. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.closing.abort('quit');
    this.unsubscribe();
    await this.broker.close();
  }

  /** One call the broker let through: sent to MAIN, held while the user has the tab, then written as text. */
  async run(job: BrowserJob, signal: AbortSignal, hardSignal?: AbortSignal): Promise<BrokerReply> {
    const pending = this.pendingClose.get(job.conv);
    if (pending !== undefined) {
      if (hardSignal?.aborted || this.closed) return endedReply(hardSignal?.aborted ? hardSignal.reason : 'quit');
      if (signal.aborted) return endedReply(signal.reason);
      const closeSent = await this.send(
        { conv: job.conv, mode: pending.mode, owner: 'none', gen: this.genOf(job.conv), op: { kind: 'close' } },
        signal,
        undefined,
        hardSignal,
      );
      if (hardSignal?.aborted || this.closed) return endedReply(hardSignal?.aborted ? hardSignal.reason : 'quit');
      if (closeSent.kind === 'aborted') return endedReply(signal.reason);
      if (this.pendingClose.get(job.conv)?.seq !== pending.seq) return endedReply('stopped');
      if (closeSent.kind !== 'reply' || !closeSent.reply.ok) return lost();
      this.pendingClose.delete(job.conv);
      if (job.call.tool !== 'browser_open') {
        this.tabs.delete(job.conv);
        return textReply(formatErrorText('no-tab'));
      }
      if (this.genOf(job.conv) > job.gen) {
        return textReply(formatErrorText('stopped', TAB_CLOSED_REASON));
      }
    }
    const op = opOf(job.call, job.origin, job.tab, job.seen);
    if (op === null) {
      return textReply(
        job.origin === null ? formatErrorText('no-tab') : formatErrorText('page-changed', TAB_REPLACED_REASON),
      );
    }
    const tab = this.tab(job.conv, job.mode);
    for (;;) {
      if (hardSignal?.aborted || this.closed) return endedReply(hardSignal?.aborted ? hardSignal.reason : 'quit');
      if (signal.aborted) return endedReply(signal.reason);
      const use = this.noteOwner(job);
      const sentAt = tab.stateSeq;
      use.sending.push(job.gen);
      const request: AgentTabRequest = { conv: job.conv, mode: job.mode, owner: job.owner, gen: job.gen, op };
      const sent = await this.send(
        request,
        signal,
        (answer) => {
          use.sending.splice(use.sending.indexOf(job.gen), 1);
          if (answer.admitted) use.admitted = true;
        },
        hardSignal,
      );
      if (hardSignal?.aborted || this.closed) return endedReply(hardSignal?.aborted ? hardSignal.reason : 'quit');
      if (signal.aborted) {
        if (!mayAct(op)) return endedReply(signal.reason);
        if (sent.kind === 'reply') {
          const reply = sent.reply;
          if (!reply.ok && (reply.code === 'sent-stopped' || reply.code === 'sent-taken-over')) {
            return this.learn(job.key, this.format(job, tab, reply, sent.tab));
          }
          if (!reply.ok && reply.code === 'stopped') {
            return textReply(formatErrorText('stopped', reply.reason));
          }
          if (reply.ok && !reply.page.stayed) {
            return textReply(formatErrorText('sent-stopped'));
          }
          if (
            !reply.ok &&
            reply.code === 'timeout' &&
            reply.reason !== null &&
            BROWSER_ERROR_REASONS.timeout?.includes(reply.reason) === true
          ) {
            return textReply(formatErrorText('sent-stopped'));
          }
          return endedReply('stopped');
        }
        return textReply(formatErrorText('sent-stopped'));
      }
      if (sent.kind === 'aborted') return endedReply(signal.reason);
      if (sent.kind === 'lost') return lost();
      const reply = sent.reply;
      if (!reply.ok && reply.code === 'user-control') {
        const end = await this.hold(job, tab, sentAt, signal);
        if (end === 'resend') continue;
        if (end === 'aborted') return endedReply(hardSignal?.aborted ? hardSignal.reason : signal.reason);
        if (end === 'closed') return textReply(formatErrorText('stopped', TAB_CLOSED_REASON));
        return textReply(formatErrorText(end));
      }
      const formatted = this.learn(job.key, this.format(job, tab, reply, sent.tab));
      if (formatted.image !== null && job.toolCallId !== undefined && job.toolCallId !== '') {
        try {
          await this.hooks.screenshot?.(job.conv, job.toolCallId, {
            mimeType: formatted.image.mimeType,
            data: formatted.image.data,
          });
        } catch {
          // Sidecar persistence failure must not break the browser_screenshot tool call itself.
        }
      }
      return formatted;
    }
  }

  /** The addresses a result text shows the model join the session's ledger, the same ones a reload replays. */
  private learn(key: string, reply: BrokerReply): BrokerReply {
    for (const add of ledgerAdds(reply.text)) this.tell(() => this.hooks.ledgerAdd(key, add));
    return reply;
  }

  private tab(conv: string, mode: ListedMode): TabView {
    let tab = this.tabs.get(conv);
    if (tab === undefined) {
      tab = { mode, walk: null, newSince: null, refs: new Map(), tab: null, url: null, state: null, stateSeq: 0 };
      this.tabs.set(conv, tab);
    }
    tab.mode = mode;
    return tab;
  }

  private noteOwner(job: BrowserJob): Use {
    let all = this.owners.get(job.key);
    if (all === undefined) {
      all = new Map();
      this.owners.set(job.key, all);
    }
    if (!all.has(job.owner)) all.set(job.owner, { conv: job.conv, mode: job.mode });
    let byOwner = this.used.get(job.key);
    if (byOwner === undefined) {
      byOwner = new Map();
      this.used.set(job.key, byOwner);
    }
    let use = byOwner.get(job.owner);
    if (use === undefined) {
      use = { conv: job.conv, mode: job.mode, admitted: false, sending: [] };
      byOwner.set(job.owner, use);
    }
    return use;
  }

  private nextId(): string {
    this.seq += 1;
    return `b-${this.seq}`;
  }

  private genOf(conv: string): number {
    return this.gens.get(conv) ?? 0;
  }

  /**
   * One op to MAIN, with the broker's timer (budget + 10 s) and the job's abort. `answered` hears MAIN's answer
   * whenever it comes, also after the abort or the timer ended the op here: MAIN may have refused it. For acting ops,
   * a soft stop (`signal`) sends `control.abort(id)` and waits up to {@link ABORT_SETTLE_WAIT_MS} for MAIN to confirm
   * whether input went out, while `hardSignal` (revoke/disconnect/quit) or service close breaks out immediately.
   */
  private send(
    request: AgentTabRequest,
    signal: AbortSignal,
    answered?: (answer: AgentTabAnswer) => void,
    hardSignal?: AbortSignal,
  ): Promise<Sent> {
    if (hardSignal?.aborted || this.closed || signal.aborted) return Promise.resolve({ kind: 'aborted' });
    const id = this.nextId();
    return new Promise((resolve) => {
      let done = false;
      let mainAborted = false;
      let graceTimer: ReturnType<typeof setTimeout> | null = null;
      const abortMain = (): void => {
        if (mainAborted) return;
        mainAborted = true;
        this.control.abort(id);
      };
      const finish = (sent: Sent): void => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        if (graceTimer !== null) clearTimeout(graceTimer);
        signal.removeEventListener('abort', onAbort);
        hardSignal?.removeEventListener('abort', onHardAbort);
        this.closing.signal.removeEventListener('abort', onHardAbort);
        resolve(sent);
      };
      const onHardAbort = (): void => {
        abortMain();
        finish({ kind: 'aborted' });
      };
      const onAbort = (): void => {
        abortMain();
        if (!mayAct(request.op) || this.closed || hardSignal?.aborted) {
          finish({ kind: 'aborted' });
          return;
        }
        if (graceTimer === null) {
          graceTimer = setTimeout(() => finish({ kind: 'aborted', timedOut: true }), ABORT_SETTLE_WAIT_MS);
        }
      };
      const timer = setTimeout(
        () => {
          abortMain();
          finish({ kind: 'lost' });
        },
        opBudget(request.op) + BROKER_WAIT_EXTRA_MS,
      );
      signal.addEventListener('abort', onAbort, { once: true });
      hardSignal?.addEventListener('abort', onHardAbort, { once: true });
      this.closing.signal.addEventListener('abort', onHardAbort, { once: true });
      let pending: Promise<unknown>;
      try {
        pending = this.control.call(id, request);
      } catch {
        finish({ kind: 'lost' });
        return;
      }
      pending.then(
        (raw) => {
          const answer = readAgentTabAnswer(raw);
          if (answer !== null) answered?.(answer);
          finish(answer === null ? { kind: 'lost' } : { kind: 'reply', ...answer });
        },
        () => finish({ kind: 'lost' }),
      );
    });
  }

  /** An op with no caller waiting for it (release, close). */
  private fireAndForget(request: AgentTabRequest): void {
    if (this.closed) return;
    void this.send(request, new AbortController().signal);
  }

  private release(conv: string, mode: ListedMode, owner: string): void {
    this.fireAndForget({ conv, mode, owner, gen: this.genOf(conv), op: { kind: 'release' } });
  }

  /** MAIN drops `owner` and its stop: the owner or its key ended. */
  private end(at: Target, owner: string): void {
    this.fireAndForget({ conv: at.conv, mode: at.mode, owner, gen: this.genOf(at.conv), op: { kind: 'end' } });
  }

  /** A host hook that throws changes nothing here: a ledger entry it failed to add only blocks more. */
  private tell(hook: () => void): void {
    try {
      hook();
    } catch {
      // The host's own failure; the call goes on.
    }
  }

  /** Waits while the user has the tab; `resend` when the tab is handed back (or was, since the call went out). */
  private async hold(job: BrowserJob, tab: TabView, sentAt: number, signal: AbortSignal): Promise<HoldEnd> {
    this.tell(() => this.hooks.holdCap(job.key, job.owner, true));
    try {
      return await new Promise<HoldEnd>((resolve) => {
        const end = (how: HoldEnd): void => {
          if (!this.holds.delete(hold)) return;
          clearTimeout(timer);
          signal.removeEventListener('abort', onAbort);
          resolve(how);
        };
        const hold: Hold = { conv: job.conv, end };
        const onAbort = (): void => end('aborted');
        const timer = setTimeout(() => end('taken-over'), TAKE_OVER_WAIT_MS);
        this.holds.add(hold);
        signal.addEventListener('abort', onAbort, { once: true });
        if (signal.aborted) end('aborted');
        else if (tab.stateSeq !== sentAt && (tab.state === 'driving' || tab.state === 'idle')) end('resend');
      });
    } finally {
      this.tell(() => this.hooks.holdCap(job.key, job.owner, false));
    }
  }

  private endHolds(conv: string, how: HoldEnd): void {
    for (const hold of this.holds) if (hold.conv === conv) hold.end(how);
  }

  /**
   * MAIN stopped the conversation's owners: those MAIN took, those it `named` (each held then, though it may have waited
   * here since), those with an op MAIN has not answered (on its way, or its answer never came) and those whose calls
   * wait here answer `stopped` from now on, whatever grant they hold, until they end. A call already on its way to MAIN
   * carries the generation from before, so MAIN refuses it. A call below `gen` (the conversation's generation before
   * this Stop) was allowed before an earlier one, MAIN refuses it too, so it stops no one. The host hears each owner,
   * for the cards it has open.
   */
  private stopOwnersOf(conv: string, gen: number, reason: string | null, named: readonly string[] = []): void {
    const hit: Array<[string, string]> = [];
    for (const [key, byOwner] of this.used) {
      for (const [owner, use] of byOwner) {
        if (use.conv !== conv || (!use.admitted && !use.sending.some((sent) => sent >= gen))) continue;
        this.broker.stopOwner(key, owner, reason);
        hit.push([key, owner]);
      }
    }
    for (const [key, byOwner] of this.owners) {
      for (const owner of named) {
        if (byOwner.get(owner)?.conv !== conv || hit.some(([k, o]) => k === key && o === owner)) continue;
        this.broker.stopOwner(key, owner, reason);
        hit.push([key, owner]);
      }
    }
    hit.push(...this.broker.stopWaiting(conv, reason, gen));
    for (const [key, owner] of hit) this.tell(() => this.hooks.stopped?.(key, owner, reason));
  }

  private onEvent(event: AgentTabEvent): void {
    // MAIN raises the generation by one at each Stop or close and sends the raised one, its `state` event first.
    const gen = event.gen - 1;
    this.gens.set(event.conv, event.gen);
    const tab = this.tabs.get(event.conv);
    if (event.kind === 'closed') {
      this.endHolds(event.conv, 'closed');
      this.stopOwnersOf(event.conv, gen, TAB_CLOSED_REASON, event.owners);
      this.tabs.delete(event.conv);
      this.tell(() => this.hooks.tabClosed?.(event.conv));
      return;
    }
    if (event.kind === 'stop') {
      this.endHolds(event.conv, 'stopped');
      this.stopOwnersOf(event.conv, gen, null, event.owners);
      return;
    }
    if (tab !== undefined) {
      tab.state = event.state;
      tab.stateSeq += 1;
    }
    if (event.state === 'driving' || event.state === 'idle') this.endHolds(event.conv, 'resend');
  }

  /**
   * Keeps the newest list, what its new items counted from (a `find` list keeps the one before), the names of the refs
   * its text showed (`shown`; a ref it left out keeps the name a text showed last), the tab they came from and the
   * address; a new document or a new tab starts the ref names over.
   */
  private remember(
    tab: TabView,
    url: string,
    walk: Walk | null,
    shown: ReadonlyMap<number, RefInfo>,
    list: { newSince: Walk | null; find: boolean },
    ranOn: number | null,
  ): void {
    tab.url = url;
    if (walk === null) return;
    if (tab.walk === null || tab.walk.doc !== walk.doc || tab.tab !== ranOn || tab.refs.size > REFS_KEPT_MAX) {
      tab.refs.clear();
    }
    tab.tab = ranOn;
    for (const [ref, info] of shown) tab.refs.set(ref, info);
    tab.walk = walk;
    if (!list.find) tab.newSince = list.newSince;
  }

  private forget(tab: TabView): void {
    tab.walk = null;
    tab.newSince = null;
    tab.refs.clear();
    tab.tab = null;
    tab.url = null;
  }

  /** `ranOn`: the agent tab the op ran on, whose refs the reply's walk holds. */
  private format(job: BrowserJob, tab: TabView, reply: AgentTabReply, ranOn: number | null): BrokerReply {
    const prev = tab.walk;
    const refs = (ref: number): RefInfo | null => tab.refs.get(ref) ?? null;
    if (!reply.ok) {
      const code: BrowserErrorCode =
        reply.code === 'failed' || reply.code === 'user-control' ? 'browser-error' : reply.code;
      if (code === 'no-tab') this.forget(tab);
      const page = reply.page;
      if (page === null || !isWebUrl(page.url)) return textReply(formatErrorText(code, reply.reason));
      // The page after a sent step may be the user's: the list, refs and address stay as they were.
      if (SENT_CODES.includes(code)) {
        return textReply(
          formatErrorText(code, null, { url: page.url, title: page.title, part: { kind: 'none' }, lines: [] }),
        );
      }
      if (!ERROR_PAGE_CODES.includes(code)) {
        tab.url = page.url;
        return textReply(formatErrorText(code, reply.reason));
      }
      const shown = errorText(code, reply.reason, {
        facts: page,
        walk: reply.walk,
        newSince: prev,
        offset: 0,
        find: null,
      });
      this.remember(tab, page.url, reply.walk, shown.refs, { newSince: prev, find: false }, ranOn);
      return textReply(shown.text);
    }
    const facts = reply.page;
    if (!isWebUrl(facts.url)) {
      this.forget(tab);
      return textReply(formatErrorText('no-tab'));
    }
    const { call } = job;
    if (call.tool === 'browser_screenshot') {
      tab.url = facts.url;
      if (reply.image === null) return lost();
      return {
        text: shotText(facts, reply.image),
        image: { mimeType: 'image/jpeg', data: reply.image.data },
      };
    }
    if (call.tool === 'browser_read') {
      tab.url = facts.url;
      if (reply.read === null) return lost();
      return textReply(readText(facts, reply.read, call.offset, call.find, job.mode));
    }
    const did = didFor(call, facts, refs);
    const offset = call.tool === 'browser_snapshot' ? call.offset : 0;
    const find = call.tool === 'browser_snapshot' ? call.find : null;
    const newSince = offset > 0 && find === null ? tab.newSince : prev;
    const shown = pageText({
      did,
      facts,
      walk: reply.walk,
      prev,
      newSince,
      offset,
      find,
      maxBytes: listMaxBytes(call.tool),
    });
    this.remember(tab, facts.url, reply.walk, shown.refs, { newSince, find: find !== null }, ranOn);
    return textReply(shown.text);
  }
}
