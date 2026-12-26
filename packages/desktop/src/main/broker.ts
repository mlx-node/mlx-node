/**
 * MAIN's half of the CONTROL PANEL connection: keep the CONTROL PANEL utilityProcess alive, and
 * hand the renderer a port straight to it.
 *
 * ## MAIN brokers, then leaves
 *
 * One `MessageChannelMain` per handshake: `port1` is transferred to the CONTROL PANEL
 * process, `port2` to the renderer. After that MAIN is not on the data path at
 * all — measured earlier, RPC kept flowing while MAIN was blocked for 3 s. A
 * relay would put every dashboard call through the process that owns the tray,
 * which is the one thing `index.ts` exists to keep unblocked.
 *
 * ## Why a channel per handshake, and not one for the app's lifetime
 *
 * A transferred port is consumed on delivery. It cannot be re-sent — only
 * replaced — so a reload, a renderer crash, or a CONTROL PANEL restart all need a fresh
 * channel. `attach` is therefore called by the *renderer* asking (via
 * `CONTROL_PANEL_READY_CHANNEL`), and mints a new one every time.
 *
 * ## Why not `createSupervisor`
 *
 * Its shape is INFERENCE's: a readiness handshake, `/health` polling, a
 * per-generation trace file for class-(b) errors, and an RPC map. CONTROL PANEL has none
 * of those and needs one thing that supervisor's `ChildHandle` deliberately
 * cannot do — transfer a port. The restart arithmetic is shared instead, from
 * `supervisor/state.ts` (Splash `RestartPolicy.after`), so the two agree on
 * what a crash loop is. Service is counted from the fork: CONTROL PANEL has
 * no Ready.
 *
 * ## The broker is the only liveness judge
 *
 * It pings the child every 5 s on the parent port and counts ticks with no
 * message of any kind from it. A tick more than 1 s off its schedule proves
 * MAIN itself did not run on time (a stall, a sleep, a clock jump), so that
 * tick is not counted. The child is restarted after 6 silent on-time ticks with no
 * turn in its last pong, or 24 while a turn runs or before its first message.
 * No page message can stop or restart it. Every stop is written to the ledger
 * before the signal, and every exit gets one `child.exit` row.
 *
 * ## The engine message
 *
 * `{type: 'mlx-engine', action: 'start' | 'stop'}` on the parent port is the
 * Engine page's Start / Stop button, the only place the app starts or stops
 * INFERENCE. It is handed to {@link BrokerDeps.engine} only from the live
 * child and only with exactly that shape; any other `mlx-engine` message is
 * reported and dropped.
 *
 * ## The app update messages
 *
 * MAIN posts `{type: 'mlx-app-update', state}` with {@link ControlPanelBroker.publishAppUpdate}: to the live child at
 * once, and again to every child right after its fork, so a restarted panel is never blank. The child answers with
 * `{type: 'mlx-app-update', action}`, the window's Restart, Check, Download or seen. Like the engine message it is
 * handed to {@link BrokerDeps.appUpdate} only from the live child and only with exactly that shape; any other
 * `mlx-app-update` message is reported and dropped.
 *
 * ## Show in Finder
 *
 * The Export for debug sheet's Show in Finder posts `{type: 'mlx-reveal', path}`. It is handed to
 * {@link BrokerDeps.reveal} only from the live child, with exactly that shape, and only for an existing file directly in
 * the user's Downloads folder named `portato-debug-*.zip`, for a picture in a day's folder of the Images page's folder,
 * and for that folder itself ({@link revealTarget}); anything else is reported and dropped.
 *
 * ## Gmail's sign-in
 *
 * Gmail's Connect posts `{type: 'mlx-gmail', action: 'open', url}` (only Google's consent page over https passes) and,
 * once the sign-in is done, `{type: 'mlx-gmail', action: 'focus'}`. Handed to {@link BrokerDeps.gmail} only from the
 * live child; anything else is reported and dropped.
 *
 * ## iMessage
 *
 * iMessage's setup posts `{type: 'mlx-imessage', action: 'open', url}` (only the exact three macOS System Settings
 * privacy pane URLs pass) and `{type: 'mlx-imessage', action: 'focus'}`. Handed to {@link BrokerDeps.imessage} only
 * from the live child; anything else is reported and dropped.
 *
 * ## Agent tabs
 *
 * The Control Panel's browser service posts `{type: 'mlx-browser-call', id, request}` and may post
 * `{type: 'mlx-browser-abort', id}`. A call is read field by field and run by {@link BrokerDeps.agentTabs}; its reply
 * goes back only to the child that asked, and only while that child is the live one. Ids are kept apart per child, so
 * a new child's `b-1` never meets an old child's op that is still winding down. A child that exits leaves its ops
 * aborted and every agent tab idle, but the tabs stay for the next child, which is first told each conversation's stop
 * generation. Tab state changes go to the live child with {@link ControlPanelBroker.sendBrowserEvent}.
 *
 * ## 1Password
 *
 * The panel's `{type: 'mlx-onepassword', id, request}` goes to {@link BrokerDeps.onePassword} (the 1Password helper,
 * which outlives any one panel) and its reply comes back as `{type: 'mlx-onepassword-reply', id, reply}` to the same
 * live child. Absent, or a message of another shape: the call is answered `stopped` or reported and dropped. Only the
 * relay ops pass, and only a reply of a kind {@link RELAY_REPLY_KINDS} lists for the op goes back; any other reply
 * goes back as `{kind: 'code', code: 'failed'}`, so no login value reaches the panel. A `resolve-key` of a saved
 * server's token link ({@link BrokerDeps.tokenLinks}) is answered `not-allowed` and never reaches the helper: that token
 * lives only in MAIN's engine target. The panel's `{type: 'mlx-onepassword-cancel', id}` aborts that call's `cancel`
 * (the helper then drops a reveal or a `resolve-key` it has not started); the call is still answered.
 *
 * ## Peek sign-in
 *
 * The panel's `{type: 'mlx-peek', id, request}` goes to {@link BrokerDeps.peek} (MAIN's Peek sign-in coordinator) and
 * its reply comes back as `{type: 'mlx-peek-reply', id, reply}` to the same live child. Absent, or a throw, answers
 * `{kind: 'refused', code: 'failed'}`, never the error's text; a message of another shape is reported and dropped.
 * A Save or Make that 1Password finished is not lost with the reply: MAIN keeps where the login went (`{account,
 * saved}`, no password) until a child says `{type: 'mlx-peek-kept', account, vaultId, itemId}` (its Password book took
 * it). One whose child was gone, or had said `mlx-closing`, or went before its book said so, goes to the live child, or
 * the next one, as `{type: 'mlx-peek-saves', saves}`, so its Password book still lists the login. A child's fills and Makes MAIN has not
 * answered are cancelled once it says `mlx-closing` or exits: no one is left to cancel them, so a fill sends nothing
 * (or MAIN empties what it sent), and a Make only skips its fill, as its 1Password write still finishes. Its relay
 * calls' `cancel`s abort then too.
 *
 * ## Notices
 *
 * The panel's `{type: 'mlx-notice', event}` goes to {@link BrokerDeps.notice} (MAIN's notice router), only from the live
 * child and only with exactly that shape; any other `mlx-notice` message is reported and dropped. A child that exits
 * leaves no notice behind: {@link BrokerDeps.noticesGone}.
 *
 * ## Personal
 *
 * The panel's `{type: 'mlx-personal', control}` goes to {@link BrokerDeps.personal}, only from the live child and only
 * with exactly that shape; anything else is reported and dropped. MAIN posts `mlx-personal-command` for a press in the
 * menu bar or on a notification, and `mlx-power` on each change, on a slow beat and right after each fork. Personal works
 * without a window, so {@link ControlPanelBroker.start} forks the child with no renderer to serve.
 *
 * Electron-free by construction: `MessageChannelMain`, `utilityProcess` and
 * `WebContents` all arrive through {@link BrokerDeps}, so every rule below is
 * reachable from a plain Node test. `control-panel-child.ts` is the Electron half and
 * makes no decisions.
 */

import { basename, dirname, isAbsolute, normalize, resolve } from 'node:path';

import type {
  AgentTabAnswer,
  AgentTabEvent,
  AgentTabRequest,
  NoticeEvent,
  PersonalCommand,
  PersonalControl,
  Presence,
  RemoteTokenLink,
} from '@mlx-node/dashboard';

import { readBrowserAbortMessage, readBrowserCallMessage } from '../control-panel/browser-messages.js';
import {
  IDLE_SILENT_TICKS,
  PEEK_SAVES_MAX,
  PING_INTERVAL_MS,
  readAppUpdateMessage,
  readEngineMessage,
  readGmailMessage,
  readIMessageMessage,
  readOnePasswordCallMessage,
  readOnePasswordCancelMessage,
  readPanelMessage,
  readPeekCallMessage,
  readPeekKeptMessage,
  readRemoteCallMessage,
  readRemotePortReadyMessage,
  readRevealMessage,
  SLOW_CALL_RECORD_MS,
  SLOW_LOOP_TICKS,
  TICK_LATE_TOLERANCE_MS,
  TURN_SILENT_TICKS,
  type AppUpdateAction,
  type EngineAction,
  type PanelMessage,
  type PeekKeptMessage,
  type SlowCall,
} from '../control-panel/liveness.js';
import { readNoticeMessage } from '../control-panel/notice-messages.js';
import { readPersonalMessage } from '../control-panel/personal-messages.js';
import { CONTROL_PANEL_BROKER_KILL_GRACE_MS } from '../control-panel/shutdown-timings.js';
import { EXIT_STARTUP_FAILED } from '../inference/exit-codes.js';
import type { PeekReply, PeekRequest } from '../onepassword/peek-protocol.js';
import { relayReply } from '../onepassword/protocol.js';
import type { LedgerRow, StopCause } from '../panel-ledger.js';
import { readsTokenLink } from '../remote/token-link.js';
import {
  backoffDoublings,
  DEFAULT_RESTART_POLICY,
  FRESH_RESTART_STATE,
  restartAfter,
  stopCause,
  type RestartPolicy,
  type RestartState,
} from './supervisor/state.js';

/** One end of a `MessageChannelMain`, as much of it as the broker touches. */
export interface BrokerPort {
  close(): void;
}

/** Structural mirror of `@mlx-node/dashboard`'s `RpcPort` so MAIN stays free of dashboard value imports. */
export interface BrokerRpcPort {
  postMessage(message: unknown): void;
  listen(events: { onMessage(data: unknown): void; onClose(): void }): () => void;
  close(): void;
}

/** Mode 1 external RPC bridge connector that attaches directly to each renderer handshake's `port1`. */
export interface ExternalRendererConnector {
  attachPort(port: BrokerRpcPort): () => void;
}

interface MainEventPort {
  postMessage(message: unknown): void;
  on(event: string, listener: (payload: unknown) => void): unknown;
  off(event: string, listener: (payload: unknown) => void): unknown;
  start(): void;
  close(): void;
}

function unwrapPortMessage(event: unknown): unknown {
  if (typeof event === 'object' && event !== null && 'data' in event) {
    return (event as { data: unknown }).data;
  }
  return event;
}

/**
 * Adapt an Electron `MessagePortMain` (or `node:worker_threads` `MessagePort` in tests)
 * into a {@link BrokerRpcPort} without importing `@mlx-node/dashboard` at runtime in MAIN.
 */
export function bindMainPort(port: BrokerPort): BrokerRpcPort {
  const mainPort = port as unknown as MainEventPort;
  return {
    postMessage(message: unknown): void {
      mainPort.postMessage(message);
    },
    listen(events): () => void {
      let closed = false;
      const onMessage = (payload: unknown): void => {
        events.onMessage(unwrapPortMessage(payload));
      };
      const onClose = (): void => {
        if (closed) return;
        closed = true;
        events.onClose();
      };
      mainPort.on('message', onMessage);
      mainPort.on('close', onClose);
      mainPort.start();
      return () => {
        mainPort.off('message', onMessage);
        mainPort.off('close', onClose);
      };
    },
    close(): void {
      mainPort.close();
    },
  };
}

/** The live CONTROL PANEL child. Not an EventEmitter — see `ChildEvents` in `supervisor/types.ts`. */
export interface ControlPanelChild {
  /**
   * Transfer one port to the CONTROL PANEL process. Throws if the channel is already
   * gone, which is the only way the broker learns about a child that died
   * between `spawn` and here.
   */
  sendPort(port: BrokerPort): void;
  /** SIGTERM. */
  kill(): void;
  /** After the grace period. `utilityProcess.kill()` cannot escalate on its own. */
  forceKill(): void;
  /** Post `{type: 'mlx-ping', n}` on the parent port. Throws if the channel is gone. */
  ping(n: number): void;
  /** Post `{type: 'mlx-app-update', state}` on the parent port. Throws if the channel is gone. */
  sendAppUpdate(state: unknown): void;
  /** Post `{type: 'mlx-remote-state', state}` on the parent port. Throws if the channel is gone. */
  sendRemoteState?(state: unknown): void;
  /** Post `{type: 'mlx-remote-reply', id, response}` on the parent port. Throws if the channel is gone. */
  sendRemoteReply?(id: string, response: unknown): void;
  /** Transfer a Remote Control client port to the CONTROL PANEL process. Throws if the channel is gone. */
  sendRemotePort?(port: BrokerPort, portId: string): void;
  /** Post `{type: 'mlx-browser-reply', id, reply, admitted, tab}` on the parent port. Throws if the channel is gone. */
  sendBrowserReply?(id: string, answer: AgentTabAnswer): void;
  /** Post `{type: 'mlx-browser-event', event}` on the parent port. Throws if the channel is gone. */
  sendBrowserEvent?(event: AgentTabEvent): void;
  /** Post `{type: 'mlx-onepassword-reply', id, reply}` on the parent port. Throws if the channel is gone. */
  sendOnePasswordReply?(id: string, reply: unknown): void;
  /** Post `{type: 'mlx-peek-reply', id, reply}` on the parent port. Throws if the channel is gone. */
  sendPeekReply?(id: string, reply: unknown): void;
  /** Post `{type: 'mlx-peek-saves', saves}` on the parent port. Throws if the channel is gone. */
  sendPeekSaves?(saves: unknown[]): void;
  /** Post `{type: 'mlx-power', presence}` on the parent port. Throws if the channel is gone. */
  sendPresence?(presence: Presence): void;
  /** Post `{type: 'mlx-personal-command', command}` on the parent port. Throws if the channel is gone. */
  sendPersonalCommand?(command: PersonalCommand): void;
  /** The OS pid once the process started, else null. */
  pid(): number | null;
}

export type BrokerEvent =
  /** A renderer is now talking to CONTROL PANEL directly. */
  | { type: 'brokered'; generation: number }
  /** The handshake could not be completed. The renderer is left with no port. */
  | { type: 'broker-failed'; generation: number; reason: string }
  | { type: 'control-panel-exited'; code: number | null; streak: number }
  /** Out of restart budget. The Control Panel window stays empty until the app restarts. */
  | { type: 'control-panel-gave-up'; message: string }
  /** An `mlx-engine` message whose shape or action is not known. Nothing was started or stopped. */
  | { type: 'engine-message-ignored'; action: string }
  /** An `mlx-app-update` message whose shape or action is not known. Nothing was asked of the updater. */
  | { type: 'app-update-message-ignored'; action: string }
  /** An `mlx-reveal` message refused: its shape, its folder, its name, or no such file. Nothing was shown. */
  | { type: 'reveal-message-ignored'; why: RevealRefusal }
  /** An `mlx-gmail` message of another shape or address. Nothing was opened. */
  | { type: 'gmail-message-ignored' }
  /** An `mlx-imessage` message of another shape or address. Nothing was opened. */
  | { type: 'imessage-message-ignored' }
  /** An `mlx-remote-call` message whose shape or action is not known. Nothing was dispatched. */
  | { type: 'remote-call-message-ignored' }
  /** An `mlx-remote-port-ready` message whose shape is not known. Nothing was settled. */
  | { type: 'remote-port-ready-message-ignored' }
  /** An `mlx-browser-call` or `mlx-browser-abort` message of another shape. Nothing ran. */
  | { type: 'browser-message-ignored' }
  /** An `mlx-onepassword` message whose shape or request is not known. Nothing reached the 1Password helper. */
  | { type: 'onepassword-message-ignored' }
  /** An `mlx-peek` message whose shape or request is not known. Nothing reached the Peek sign-in coordinator. */
  | { type: 'peek-message-ignored' }
  /** An `mlx-notice` message of another shape, or with no router to take it. No one is told. */
  | { type: 'notice-message-ignored' }
  /** An `mlx-personal` message of another shape, or with nobody to take it. Nothing changed. */
  | { type: 'personal-message-ignored' };

/** MAIN's agent tabs, as the broker hands them the Control Panel's ops. */
export interface BrokerAgentTabs {
  /** Always answers. */
  call(id: string, request: AgentTabRequest): Promise<AgentTabAnswer>;
  abort(id: string): void;
  /** The Control Panel exited: its ops end and every tab goes idle. */
  childGone(): void;
  /** The events a new child is told first: each conversation's stop generation, which its calls must carry. */
  snapshot(): AgentTabEvent[];
}

/**
 * Everything that touches Electron. `Target` is the renderer handle — a
 * `WebContents` in production, anything at all in a test.
 */
export interface BrokerDeps<Target> {
  /** Fork the CONTROL PANEL entry. `onExit` fires exactly once per child; `onMessage` for each parent-port message. */
  spawn(events: { onExit(code: number | null): void; onMessage(message: unknown): void }): ControlPanelChild;
  createChannel(): { port1: BrokerPort; port2: BrokerPort };
  /**
   * Hand `port` and its broker generation to `target`. Throws if the renderer
   * is gone.
   */
  sendToRenderer(target: Target, port: BrokerPort, generation: number): void;
  /**
   * Is this renderer still there? Read before re-brokering after a restart: a
   * `WebContents` that has been destroyed since it asked must not be handed a
   * port, and `postMessage` on one throws rather than returning.
   */
  isRendererAlive(target: Target): boolean;
  report(event: BrokerEvent): void;
  /** The Engine page asked to start or stop the inference engine. Called only for a valid message of the live child. */
  engine(action: EngineAction): void;
  /** The window asked the app updater for something. Called only for a valid message of the live child. */
  appUpdate(action: AppUpdateAction): void;
  /** Show in Finder for a saved debug export or picture. Absent: every `mlx-reveal` message is refused. */
  reveal?: RevealDeps;
  /** Gmail's sign-in: the system browser, and the window to the front. Absent: every `mlx-gmail` message is dropped. */
  gmail?: { open(url: string): void; focus(): void };
  /** iMessage's setup: System Settings privacy panes, and the window to the front. Absent: every `mlx-imessage` message is dropped. */
  imessage?: { open(url: string): void; focus(): void };
  /** Remote access action handler in MAIN. Absent: every `mlx-remote-call` receives a 503 `E_UNAVAILABLE` reply. */
  remoteCall?: (request: unknown) => Promise<unknown>;
  /** The window's agent tabs. Absent: every `mlx-browser-call` is answered `no-window`. */
  agentTabs?: BrokerAgentTabs;
  /**
   * The 1Password helper (`onepassword-host.ts`). Never rejects. `cancel` aborts when the panel says nobody waits for
   * the call. Absent: every call is answered `stopped`.
   */
  onePassword?: (request: unknown, cancel?: AbortSignal) => Promise<unknown>;
  /** The token links of the saved mlx serve servers (`remote/manager.ts`), read on each relay `resolve-key`. */
  tokenLinks?: () => readonly RemoteTokenLink[];
  /** Peek sign-in (`peek-signin.ts`). Absent: every call is answered `{kind: 'refused', code: 'failed'}`. */
  peek?: (request: PeekRequest) => Promise<unknown>;
  /** The notice router (`notices.ts`). Never throws. Absent: every `mlx-notice` message is dropped. */
  notice?: (event: NoticeEvent) => void;
  /** The Control Panel exited: its notices and its viewers are gone. Never throws. */
  noticesGone?: () => void;
  /** What Personal says of itself (`personal.ts`). Never throws. Absent: every `mlx-personal` message is dropped. */
  personal?: (control: PersonalControl) => void;
  /** The Control Panel exited: what it said of Personal no longer holds. Never throws. */
  personalGone?: () => void;
  /** Sleep, lock, idle time and battery as they are now, for a new child. Never throws. */
  presence?: () => Presence;
  /** Append one ledger row and return its row id. Never throws; a failed write changes nothing here. */
  record(row: LedgerRow): string | null;
  now(): number;
  /** `setTimeout`, returning its cancel. */
  delay(fn: () => void, ms: number): () => void;
}

export interface ControlPanelBroker<Target> {
  /**
   * The renderer says it is listening. Spawns CONTROL PANEL if it is not up, mints a
   * fresh channel, and hands out both ends.
   *
   * Never throws: a failed handshake is reported and leaves the window empty,
   * which is a visible failure, whereas a throw out of an `ipcMain` handler is
   * an unhandled rejection in MAIN.
   */
  attach(target: Target): void;
  /** Spawns CONTROL PANEL if it is not up, with no renderer. Never throws. */
  start(): void;
  /** Post the computer's state to the live child; dropped when none is up. Never throws. */
  sendPresence(presence: Presence): void;
  /** Post a press to the live child. False when none is up to take it. Never throws. */
  sendPersonalCommand(command: PersonalCommand): boolean;
  /** How many channels have been minted. 1 after the first successful attach. */
  generation(): number;
  /** Whether a CONTROL PANEL child is currently up. */
  running(): boolean;
  /** Number of open turns reported by the live CONTROL PANEL child's last pong, or 0. */
  openTurns(): number;
  /** Keep `state` as the app update state, and post it to the live child and to every later one. Never throws. */
  publishAppUpdate(state: unknown): void;
  /** Keep `state` as the remote access state, and post it to the live child and to every later one. Never throws. */
  sendRemoteState(state: unknown): void;
  /** Post an agent tab's state change or close to the live child; dropped when none is up. Never throws. */
  sendBrowserEvent(event: AgentTabEvent): void;
  /**
   * Open an additional concurrent remote client channel into the CONTROL PANEL process.
   * Spawns CONTROL PANEL if not yet up and waits for its bounded ready acknowledgement;
   * returns `port2` for MAIN's gateway, or `null` when unavailable, rejected, timed out, or disposed.
   */
  openRemotePort(timeoutMs?: number): Promise<BrokerPort | null>;
  /**
   * Route the local renderer to an external RPC bridge (Mode 1 Remote Control) or restore it to the local
   * CONTROL PANEL when passed `null`.
   */
  setExternalRenderer(connector: ExternalRendererConnector | null): void;
  /**
   * SIGTERM the child and resolve when it is gone, escalating after
   * `killGraceMs`. Awaited during quit: CONTROL PANEL owns the download manager, whose
   * shutdown aborts in-flight transfers so a partial multi-GB `.staging` tree is
   * not orphaned. Idempotent.
   */
  dispose(): Promise<void>;
}

export interface BrokerOptions {
  restart?: Partial<RestartPolicy>;
  /** SIGTERM → SIGKILL window during {@link ControlPanelBroker.dispose}. */
  killGraceMs?: number;
}

export function createControlPanelBroker<Target>(
  deps: BrokerDeps<Target>,
  options: BrokerOptions = {},
): ControlPanelBroker<Target> {
  const policy: RestartPolicy = { ...DEFAULT_RESTART_POLICY, ...options.restart };
  backoffDoublings(policy);
  const killGraceMs = options.killGraceMs ?? CONTROL_PANEL_BROKER_KILL_GRACE_MS;

  let child: ControlPanelChild | null = null;
  let generation = 0;
  let disposed = false;
  /** Splash's stop message once restarting stopped. */
  let gaveUp: string | null = null;
  let restartState: RestartState = FRESH_RESTART_STATE;
  /** When the current child was forked: its service, for the restart policy. */
  let spawnedAtMs = 0;
  /** The last fork threw ENOENT: a missing entry stays missing (Splash `EngineLaunchFailed`). */
  let forkMissing = false;
  let cancelRestart: (() => void) | null = null;
  let recovery: { target: ControlPanelChild; cancelEscalation: () => void } | null = null;
  /** What the broker knows of the live child: its liveness count, its last pong, and why it was asked to stop. */
  let watch: Watch | null = null;
  let forks = 0;
  /**
   * The renderer that last asked. Kept so a child that comes back after a crash
   * can be re-brokered without the page having to notice and ask again — its
   * port simply died under it, and a dashboard that stays blank until the user
   * thinks to reload is the failure this whole restart path is for.
   */
  let lastTarget: Target | null = null;
  let exitWaiters: (() => void)[] = [];
  /** Why the last `ensureChild` came back empty, for the one report `attach` makes. */
  let spawnFailure: string | null = null;
  let appUpdateState: unknown = null;
  let lastRemoteState: unknown = null;
  let hasRemoteState = false;
  /** Default bounded wait for CONTROL PANEL's `mlx-remote-port-ready` acknowledgement. */
  const DEFAULT_REMOTE_PORT_READY_TIMEOUT_MS = 5_000;
  let nextRemotePortId = 0;
  /** Pending `openRemotePort()` handshakes awaiting `mlx-remote-port-ready` from the live child. */
  const pendingRemotePorts = new Map<string, PendingRemotePort>();
  /** Tracked host-side `port2` ends opened via {@link ControlPanelBroker.openRemotePort}, with close-listener detach. */
  const openRemotePorts = new Map<BrokerPort, () => void>();
  /** Grace window for a retiring Mode 1 external attachment to deliver its final `/api/remote/connect` response. */
  const RETIRED_EXTERNAL_ATTACHMENT_DRAIN_MS = 30_000;

  /** Mode 1 external bridge connector currently owning the renderer, or `null` when attached to local CONTROL PANEL. */
  let externalConnector: ExternalRendererConnector | null = null;
  /** Active renderer `port1` attachment bound directly to `externalConnector`. */
  let externalAttachment: ExternalAttachment | null = null;
  /** Cleanup callbacks for retiring external attachments draining their final response. */
  const retiringExternalAttachments = new Set<() => void>();

  function sendAppUpdate(target: ControlPanelChild): void {
    if (appUpdateState === null) return;
    try {
      target.sendAppUpdate(appUpdateState);
    } catch {
      // A channel that is gone means an exit is on its way; the next child gets the state after its fork.
    }
  }

  /**
   * Saves and Makes 1Password finished, oldest first, `{account, saved}` (never a password), each kept until a child
   * says its book took it (`mlx-peek-kept`): a child can go after its reply was posted and before its book wrote the
   * login. `sentTo` is the child last given it, which is not given it again.
   */
  const unkept: Array<{ account: string; saved: unknown; sentTo: ControlPanelChild | null }> = [];

  function keepSave(request: PeekRequest, reply: unknown): (typeof unkept)[number] | null {
    if (request.op !== 'save' && request.op !== 'make') return null;
    if (typeof reply !== 'object' || reply === null) return null;
    const { kind, saved } = reply as { kind?: unknown; saved?: unknown };
    if (kind !== 'saved' && kind !== 'made') return null;
    if (unkept.length === PEEK_SAVES_MAX) unkept.shift();
    const entry = { account: request.account, saved, sentTo: null };
    unkept.push(entry);
    return entry;
  }

  /** A child's book took this login: MAIN keeps it for no later child. */
  function forgetSave(kept: PeekKeptMessage): void {
    const at = unkept.findIndex(({ account, saved }) => {
      if (account !== kept.account || typeof saved !== 'object' || saved === null) return false;
      const { vaultId, itemId } = saved as { vaultId?: unknown; itemId?: unknown };
      return vaultId === kept.vaultId && itemId === kept.itemId;
    });
    if (at !== -1) unkept.splice(at, 1);
  }

  /** The child that may take Peek replies and late saves: the live one, unless it said it is closing. */
  function peekChild(): ControlPanelChild | null {
    return child !== null && watch !== null && watch.child === child && !closing(watch) ? child : null;
  }

  /** Stops in MAIN each fill and Make `w`'s child is still waiting for: once per guest, as `cancel` is per guest. */
  function cancelPeekJobs(w: Watch): void {
    const guests = new Set([...w.peekJobs].map((job) => job.guest));
    w.peekJobs.clear();
    const invoke = deps.peek;
    if (invoke === undefined) return;
    for (const guest of guests) {
      try {
        void invoke({ op: 'cancel', guest }).catch(() => {});
      } catch {
        // A coordinator that throws has nothing of this guest's left to stop.
      }
    }
  }

  /** Aborts every 1Password call `w`'s child still waits for: once it is closing or gone, no one cancels them. */
  function cancelOnePasswordCalls(w: Watch): void {
    const calls = [...w.onePasswordCalls.values()];
    w.onePasswordCalls.clear();
    for (const call of calls) call.abort();
  }

  function sendLateSaves(target: ControlPanelChild): void {
    const due = unkept.filter((entry) => entry.sentTo !== target);
    if (due.length === 0 || target.sendPeekSaves === undefined) return;
    try {
      target.sendPeekSaves(due.map(({ account, saved }) => ({ account, saved })));
      for (const entry of due) entry.sentTo = target;
    } catch {
      // A channel that is gone means an exit is on its way; the next child gets them after its fork.
    }
  }

  function pushRemoteState(target: ControlPanelChild): void {
    if (!hasRemoteState) return;
    try {
      target.sendRemoteState?.(lastRemoteState);
    } catch {
      // A channel that is gone means an exit is on its way; the next child gets the state after its fork.
    }
  }

  /** Without it a new child stamps its calls 0, and MAIN refuses every call of a conversation that was ever stopped. */
  function pushBrowserGens(target: ControlPanelChild): void {
    try {
      for (const event of deps.agentTabs?.snapshot() ?? []) target.sendBrowserEvent?.(event);
    } catch {
      // The tabs' own failure, or a channel that is gone (an exit is on its way); the fork goes on.
    }
  }

  function pushPresence(target: ControlPanelChild, presence: Presence | undefined): void {
    if (presence === undefined) return;
    try {
      target.sendPresence?.(presence);
    } catch {
      // A channel that is gone means an exit is on its way; the next child gets it after its fork.
    }
  }

  function failAllPendingRemotePorts(): void {
    const entries = [...pendingRemotePorts.values()];
    pendingRemotePorts.clear();
    for (const entry of entries) {
      entry.settle(false);
    }
  }

  function closeAllRemotePorts(): void {
    const entries = [...openRemotePorts.entries()];
    openRemotePorts.clear();
    for (const [port, detach] of entries) {
      try {
        detach();
      } catch {
        // Ignore detach errors during teardown.
      }
      closeQuietly(port);
    }
  }

  function closeAllRetiringExternalAttachments(): void {
    const cleanups = [...retiringExternalAttachments];
    retiringExternalAttachments.clear();
    for (const finish of cleanups) finish();
  }

  function closeQuietly(port: BrokerPort | null): void {
    if (port === null) return;
    try {
      port.close();
    } catch {
      // Closing a port whose peer is already gone is the normal shutdown race.
    }
  }

  function record(row: LedgerRow): string | null {
    try {
      return deps.record(row);
    } catch {
      return null;
    }
  }

  function heard(w: Watch, value: unknown): void {
    if (watch !== w) return;
    const now = deps.now();
    w.heard = true;
    w.everHeard = true;
    w.lastHeardAt = now;
    if (w.slowLoopSince !== null) {
      record({ k: 'slow', op: 'loop', target: 'panel', state: 'done', ageMs: now - w.slowLoopSince });
      w.slowLoopSince = null;
    }
    const engine = readEngineMessage(value);
    if (engine === 'invalid') {
      deps.report({ type: 'engine-message-ignored', action: actionOf(value) });
      return;
    }
    if (engine !== null) {
      deps.engine(engine.action);
      return;
    }
    const update = readAppUpdateMessage(value);
    if (update === 'invalid') {
      deps.report({ type: 'app-update-message-ignored', action: actionOf(value) });
      return;
    }
    if (update !== null) {
      deps.appUpdate(update.action);
      return;
    }
    const reveal = readRevealMessage(value);
    if (reveal !== null) {
      const target: ReturnType<typeof revealTarget> =
        reveal === 'invalid' || deps.reveal === undefined
          ? { ok: false, why: 'shape' }
          : revealTarget(reveal.path, deps.reveal);
      if (target.ok && target.folder === true) deps.reveal?.images?.open(target.path);
      else if (target.ok) deps.reveal?.show(target.path);
      else deps.report({ type: 'reveal-message-ignored', why: target.why });
      return;
    }
    const gmail = readGmailMessage(value);
    if (gmail !== null) {
      if (gmail === 'invalid' || deps.gmail === undefined) deps.report({ type: 'gmail-message-ignored' });
      else if (gmail.action === 'open') deps.gmail.open(gmail.url);
      else deps.gmail.focus();
      return;
    }
    const imessage = readIMessageMessage(value);
    if (imessage !== null) {
      if (imessage === 'invalid' || deps.imessage === undefined) deps.report({ type: 'imessage-message-ignored' });
      else if (imessage.action === 'open') deps.imessage.open(imessage.url);
      else deps.imessage.focus();
      return;
    }
    const remoteCall = readRemoteCallMessage(value);
    if (remoteCall !== null) {
      if (remoteCall === 'invalid') {
        deps.report({ type: 'remote-call-message-ignored' });
        return;
      }
      const targetChild = w.child;
      const replyIfLive = (response: unknown): void => {
        if (disposed || watch !== w || child !== targetChild) return;
        try {
          targetChild.sendRemoteReply?.(remoteCall.id, response);
        } catch {
          // Channel closed while the remote action was in flight; exit handling owns what follows.
        }
      };
      if (deps.remoteCall === undefined) {
        replyIfLive({
          ok: false,
          status: 503,
          code: 'E_UNAVAILABLE',
          message: 'Remote access is not available in this session.',
        });
        return;
      }
      const invoke = deps.remoteCall;
      void Promise.resolve()
        .then(() => invoke(remoteCall.request))
        .then(
          (response) => replyIfLive(response),
          (error: unknown) =>
            replyIfLive({
              ok: false,
              status: 500,
              code: 'E_INTERNAL',
              message: describe(error),
            }),
        );
      return;
    }
    const browserCall = readBrowserCallMessage(value);
    if (browserCall !== null) {
      if (browserCall === 'invalid') {
        deps.report({ type: 'browser-message-ignored' });
        return;
      }
      const targetChild = w.child;
      const replyIfLive = (answer: AgentTabAnswer): void => {
        if (disposed || watch !== w || child !== targetChild) return;
        try {
          targetChild.sendBrowserReply?.(browserCall.id, answer);
        } catch {
          // Channel closed while the op ran; exit handling owns what follows.
        }
      };
      const tabs = deps.agentTabs;
      if (tabs === undefined) {
        replyIfLive({
          reply: { ok: false, code: 'no-window', reason: null, page: null, walk: null },
          admitted: false,
          tab: null,
        });
        return;
      }
      // Tabs that threw leave MAIN no answer: it does not know if they took the owner, so it sends none, and the panel's
      // timer ends the call with the send's generation kept.
      void Promise.resolve()
        .then(() => tabs.call(browserOpId(w, browserCall.id), browserCall.request))
        .then(replyIfLive, () => undefined);
      return;
    }
    const browserAbort = readBrowserAbortMessage(value);
    if (browserAbort !== null) {
      if (browserAbort === 'invalid') deps.report({ type: 'browser-message-ignored' });
      else deps.agentTabs?.abort(browserOpId(w, browserAbort.id));
      return;
    }
    const onePassword = readOnePasswordCallMessage(value);
    if (onePassword !== null) {
      if (onePassword === 'invalid') {
        deps.report({ type: 'onepassword-message-ignored' });
        return;
      }
      const targetChild = w.child;
      const replyIfLive = (reply: unknown): void => {
        if (disposed || watch !== w || child !== targetChild) return;
        try {
          targetChild.sendOnePasswordReply?.(onePassword.id, relayReply(onePassword.request.op, reply));
        } catch {
          // Channel closed while 1Password was asked; exit handling owns what follows.
        }
      };
      if (readsTokenLink(onePassword.request, deps.tokenLinks?.() ?? [])) {
        replyIfLive({ kind: 'code', code: 'not-allowed' });
        return;
      }
      const invoke = deps.onePassword;
      if (invoke === undefined) {
        replyIfLive({ kind: 'stopped', message: '1Password is not available in this session.' });
        return;
      }
      const cancel = new AbortController();
      w.onePasswordCalls.set(onePassword.id, cancel);
      const settled = (): void => {
        if (w.onePasswordCalls.get(onePassword.id) === cancel) w.onePasswordCalls.delete(onePassword.id);
      };
      void Promise.resolve()
        .then(() => invoke(onePassword.request, cancel.signal))
        .then(replyIfLive, (error: unknown) => replyIfLive({ kind: 'stopped', message: describe(error) }))
        .finally(settled);
      return;
    }
    const onePasswordCancel = readOnePasswordCancelMessage(value);
    if (onePasswordCancel !== null) {
      if (onePasswordCancel === 'invalid') deps.report({ type: 'onepassword-message-ignored' });
      else w.onePasswordCalls.get(onePasswordCancel.id)?.abort();
      return;
    }
    const peek = readPeekCallMessage(value);
    if (peek !== null) {
      if (peek === 'invalid') {
        deps.report({ type: 'peek-message-ignored' });
        return;
      }
      const targetChild = w.child;
      const job = peek.request.op === 'fill' || peek.request.op === 'make' ? { guest: peek.request.guest } : null;
      const replyIfLive = (reply: unknown): void => {
        if (job !== null) w.peekJobs.delete(job);
        if (disposed) return;
        const save = keepSave(peek.request, reply);
        if (peekChild() !== targetChild) {
          const live = peekChild();
          if (live !== null) sendLateSaves(live);
          return;
        }
        try {
          targetChild.sendPeekReply?.(peek.id, reply);
          if (save !== null) save.sentTo = targetChild;
        } catch {
          // Channel closed while the call ran; exit handling owns what follows, and the next child gets a save.
        }
      };
      const failed: PeekReply = { kind: 'refused', code: 'failed' };
      const invoke = deps.peek;
      if (invoke === undefined) {
        replyIfLive(failed);
        return;
      }
      if (job !== null) w.peekJobs.add(job);
      void Promise.resolve()
        .then(() => invoke(peek.request))
        .then(replyIfLive, () => replyIfLive(failed));
      return;
    }
    const kept = readPeekKeptMessage(value);
    if (kept !== null) {
      if (kept === 'invalid') deps.report({ type: 'peek-message-ignored' });
      else forgetSave(kept);
      return;
    }
    const notice = readNoticeMessage(value);
    if (notice !== null) {
      if (notice === 'invalid' || deps.notice === undefined) deps.report({ type: 'notice-message-ignored' });
      else deps.notice(notice.event);
      return;
    }
    const personal = readPersonalMessage(value);
    if (personal !== null) {
      if (personal === 'invalid' || deps.personal === undefined) deps.report({ type: 'personal-message-ignored' });
      else deps.personal(personal);
      return;
    }
    const remotePortReady = readRemotePortReadyMessage(value);
    if (remotePortReady !== null) {
      if (remotePortReady === 'invalid') {
        deps.report({ type: 'remote-port-ready-message-ignored' });
        return;
      }
      const pending = pendingRemotePorts.get(remotePortReady.portId);
      if (pending !== undefined && pending.watch === w) {
        pending.settle(remotePortReady.ok);
      }
      return;
    }
    const message = readPanelMessage(value);
    if (message !== null) onPanelMessage(w, message);
  }

  function onPanelMessage(w: Watch, message: PanelMessage): void {
    if (message.type === 'mlx-closing') {
      w.cancelled = message.convs;
      cancelPeekJobs(w);
      cancelOnePasswordCalls(w);
      return;
    }
    if (message.type === 'mlx-worker') {
      record({
        k: 'intent',
        what: 'worker.restart',
        cause: 'panel.worker_down',
        reason: message.reason,
        ...(message.route === null ? {} : { route: message.route }),
        ...(message.ageMs === null ? {} : { ageMs: message.ageMs }),
        attempt: message.attempt,
        open: message.open,
        ...targetOf(w),
      });
      return;
    }
    w.open = message.open;
    w.convs = message.convs;
    w.slow = message.slow;
    const slow = message.slow;
    if (slow !== null && slow.ageMs >= SLOW_CALL_RECORD_MS && !w.slowCalls.has(slow.call)) {
      w.slowCalls.add(slow.call);
      record({
        k: 'slow',
        op: 'rpc',
        state: 'open',
        ...(slow.route === null ? {} : { route: slow.route }),
        ...(slow.thread === null ? {} : { thread: slow.thread }),
        ageMs: slow.ageMs,
        wq: slow.wq,
        wbusyMs: slow.wbusyMs,
        ...(slow.wroute === null ? {} : { wroute: slow.wroute }),
      });
    }
  }

  function targetOf(w: Watch): { target?: string } {
    return w.spawnRow === null ? {} : { target: w.spawnRow };
  }

  function armTick(w: Watch): void {
    w.expectedAt = deps.now() + PING_INTERVAL_MS;
    w.cancelTick = deps.delay(() => tick(w), PING_INTERVAL_MS);
  }

  function tick(w: Watch): void {
    w.cancelTick = null;
    if (watch !== w || child !== w.child || recovery !== null || w.intent !== null || disposed) return;
    const now = deps.now();
    // A late tick is not counted: a stalled MAIN, a sleep or a clock jump is not the child's silence. Resetting
    // instead would let one late tick per limit keep a dead child forever.
    if (w.heard) w.silentTicks = 0;
    else if (Math.abs(now - w.expectedAt) <= TICK_LATE_TOLERANCE_MS) w.silentTicks += 1;
    w.heard = false;
    const limit = !w.everHeard || w.open > 0 ? TURN_SILENT_TICKS : IDLE_SILENT_TICKS;
    if (w.silentTicks === SLOW_LOOP_TICKS && w.slowLoopSince === null) {
      w.slowLoopSince = w.lastHeardAt;
      record({ k: 'slow', op: 'loop', target: 'panel', state: 'open', ageMs: now - w.lastHeardAt });
    }
    if (w.silentTicks >= limit) {
      stopUnanswering(w, now);
      return;
    }
    w.n += 1;
    try {
      w.child.ping(w.n);
    } catch {
      // A channel that is gone means an exit is on its way; its handler owns what follows.
    }
    armTick(w);
  }

  /** The child said nothing for the whole limit while MAIN ran on time: restart it, and write why first. */
  function stopUnanswering(w: Watch, now: number): void {
    const stage = !w.everHeard ? 'start' : w.open > 0 ? 'turn' : 'idle';
    const row = record({
      k: 'intent',
      what: 'panel.stop',
      cause: 'main.panel_no_pong',
      stage,
      // The judged silence: this many pings in a row, each on time, got no message back.
      ageMs: w.silentTicks * PING_INTERVAL_MS,
      open: w.open,
      convs: w.convs,
      ...(w.slow?.route == null ? {} : { route: w.slow.route }),
      ...(w.slow?.thread == null ? {} : { thread: w.slow.thread }),
      ...targetOf(w),
    });
    stopChild(w, { row, at: now, cause: 'main.panel_no_pong' });
  }

  /** SIGTERM `w`'s child with the intent already recorded, and SIGKILL it after the grace. */
  function stopChild(w: Watch, intent: Intent): void {
    w.intent = intent;
    if (w.cancelTick !== null) {
      w.cancelTick();
      w.cancelTick = null;
    }
    const live = w.child;
    // Install the escalation before SIGTERM: a test double (and some process
    // wrappers) may report exit synchronously from `kill()`.
    const cancelEscalation = deps.delay(() => {
      if (child !== live) return;
      record({
        k: 'intent',
        what: 'panel.kill',
        cause: 'main.kill_escalation',
        ...(intent.row === null ? {} : { by: intent.row }),
        ...targetOf(w),
      });
      try {
        live.forceKill();
      } catch {
        // A raced exit is success; its onExit path owns the restart.
      }
    }, killGraceMs);
    recovery = { target: live, cancelEscalation };
    try {
      live.kill();
    } catch {
      // The scheduled escalation remains armed and makes a second, uncatchable attempt via SIGKILL.
    }
  }

  /** One `child.exit` row per exit of a forked child. */
  function recordExit(w: Watch, code: number | null, crashes: number): void {
    const now = deps.now();
    const intent = w.intent;
    const cause: StopCause = intent?.cause ?? (code === 0 ? 'os.signal_term' : 'panel.exit_unasked');
    const pid = w.child.pid();
    record({
      k: 'child.exit',
      role: 'panel',
      ...(w.spawnRow === null ? {} : { child: w.spawnRow }),
      ...(pid === null ? {} : { pid }),
      ...(code === null ? {} : { code }),
      asked: intent !== null,
      cause,
      ...(intent?.row == null ? {} : { by: intent.row }),
      ...(intent === null ? {} : { sinceIntentMs: now - intent.at }),
      uptimeMs: now - w.spawnedAt,
      crashes,
      open: w.open,
      convs: w.convs,
      ...(w.cancelled === null ? {} : { cancelled: w.cancelled }),
    });
  }

  function ensureChild(): ControlPanelChild | null {
    if (child !== null) return child;
    if (disposed || gaveUp !== null) return null;
    spawnedAtMs = deps.now();
    spawnFailure = null;
    forkMissing = false;
    let w: Watch | null = null;
    try {
      child = deps.spawn({
        onExit: (code) => onExit(code),
        onMessage: (message) => {
          if (w !== null) heard(w, message);
        },
      });
    } catch (error) {
      // A fork that fails outright — a missing `dist/control-panel/index.js`, a bad
      // executable — never produces an `exit`, so nothing else would run the
      // restart budget and the broker would sit with nothing scheduled and
      // nothing to report. Synthesise the exit, exactly as the INFERENCE
      // supervisor does for a transport that reports `error` and no `exit`.
      spawnFailure = `control panel failed to fork: ${describe(error)}`;
      forkMissing = isMissingFile(error);
      onExit(null);
      return null;
    }
    forks += 1;
    const pid = child.pid();
    const spawnRow = record({ k: 'child.spawn', role: 'panel', gen: forks, ...(pid === null ? {} : { pid }) });
    w = {
      child,
      gen: forks,
      spawnRow,
      spawnedAt: spawnedAtMs,
      heard: false,
      everHeard: false,
      lastHeardAt: spawnedAtMs,
      silentTicks: 0,
      expectedAt: 0,
      cancelTick: null,
      n: 0,
      open: 0,
      convs: [],
      slow: null,
      slowCalls: new Set(),
      slowLoopSince: null,
      cancelled: null,
      intent: null,
      peekJobs: new Set(),
      onePasswordCalls: new Map(),
    };
    watch = w;
    armTick(w);
    sendAppUpdate(child);
    pushRemoteState(child);
    pushBrowserGens(child);
    sendLateSaves(child);
    pushPresence(child, deps.presence?.());
    return child;
  }

  function onExit(code: number | null): void {
    const exited = child;
    child = null;
    failAllPendingRemotePorts();
    closeAllRemotePorts();
    try {
      deps.agentTabs?.childGone();
    } catch {
      // The tabs' own failure; the restart below must still run.
    }
    deps.noticesGone?.();
    deps.personalGone?.();
    const exitedWatch = watch !== null && watch.child === exited ? watch : null;
    if (exitedWatch !== null) {
      watch = null;
      exitedWatch.cancelTick?.();
      exitedWatch.cancelTick = null;
      cancelPeekJobs(exitedWatch);
      cancelOnePasswordCalls(exitedWatch);
    }
    if (recovery?.target === exited) {
      recovery.cancelEscalation();
      recovery = null;
    }
    const waiters = exitWaiters;
    exitWaiters = [];
    for (const waiter of waiters) waiter();
    if (disposed) {
      if (exitedWatch !== null) recordExit(exitedWatch, code, restartState.streak);
      return;
    }

    // Every non-disposal CONTROL PANEL exit consumes the crash budget. That
    // includes a liveness restart: repeatedly wedging is a crash loop even
    // though MAIN delivered the terminating signal. An exit code of 0 still
    // does not make it healthy.
    const permanent = forkMissing || code === EXIT_STARTUP_FAILED;
    const after = restartAfter(policy, restartState, { servedMs: deps.now() - spawnedAtMs, permanent });
    restartState = after.state;
    const decision = after.decision;
    if (exitedWatch !== null) recordExit(exitedWatch, code, restartState.streak);
    deps.report({ type: 'control-panel-exited', code, streak: restartState.streak });

    if (decision.action === 'give-up') {
      const cause = stopCause(policy, decision.permanent, spawnFailure ?? `exited ${code ?? 'with no status'}`);
      gaveUp = `stopped restarting the control panel: ${cause}. Quit and reopen the app after fixing the cause.`;
      deps.report({ type: 'control-panel-gave-up', message: gaveUp });
      return;
    }
    cancelRestart = deps.delay(() => {
      cancelRestart = null;
      if (disposed) return;
      // Re-broker on the way back up. The renderer's old port died with the old
      // process; it is holding a channel to nothing until it gets a new one.
      // When an external renderer (Mode 1 Remote Control) is active, only respawn
      // the local child in the background so it never hijacks the remote renderer.
      const target = lastTarget;
      if (externalConnector === null && target !== null && deps.isRendererAlive(target)) attach(target);
      else ensureChild();
    }, decision.delayMs);
  }

  function attachExternal(target: Target, connector: ExternalRendererConnector): void {
    if (disposed) return;
    if (externalAttachment !== null) {
      externalAttachment.closeNow();
    }

    const { port1, port2 } = deps.createChannel();
    generation += 1;

    const rawMainPort = bindMainPort(port1);
    const maybeEmitter = port1 as unknown as {
      on?: (event: string, listener: () => void) => unknown;
      off?: (event: string, listener: () => void) => unknown;
    };

    let retired = false;
    let closed = false;
    let attachCompleted = false;
    let connectorDetached = false;
    let detachConnector: () => void = () => {};
    let cancelDrain: (() => void) | null = null;
    let activeListener: {
      events: { onMessage(data: unknown): void; onClose(): void };
      detachRaw: () => void;
      closeDelivered: boolean;
    } | null = null;

    const invokeDetachConnector = (): void => {
      if (!attachCompleted || connectorDetached) return;
      connectorDetached = true;
      const fn = detachConnector;
      detachConnector = () => {};
      try {
        fn();
      } catch {
        // Ignore detach errors during teardown.
      }
    };

    const finish = (notifyListenerClose: boolean): void => {
      if (closed) return;
      closed = true;
      retired = true;
      if (externalAttachment === attachment) {
        externalAttachment = null;
      }
      retiringExternalAttachments.delete(closeNow);
      if (cancelDrain !== null) {
        const cancel = cancelDrain;
        cancelDrain = null;
        try {
          cancel();
        } catch {
          // Ignore.
        }
      }
      try {
        detachRawClose();
      } catch {
        // Ignore.
      }
      const listener = activeListener;
      activeListener = null;
      if (listener !== null) {
        try {
          listener.detachRaw();
        } catch {
          // Ignore.
        }
        if (notifyListenerClose && !listener.closeDelivered) {
          listener.closeDelivered = true;
          try {
            listener.events.onClose();
          } catch {
            // Ignore listener errors during close.
          }
        }
      }
      invokeDetachConnector();
      closeQuietly(port1);
    };

    const closeNow = (): void => {
      finish(false);
    };

    const onRawPortClose = (): void => {
      // Renderer crashed/reloaded/closed: deliver onClose to the bridge and invoke detach()
      // immediately so zero remote calls or subscriptions remain attached.
      finish(true);
    };

    let detachRawClose = (): void => {};
    if (typeof maybeEmitter.on === 'function') {
      maybeEmitter.on('close', onRawPortClose);
      detachRawClose = () => {
        maybeEmitter.off?.('close', onRawPortClose);
      };
    }

    const retire = (drain: boolean): void => {
      if (closed) return;
      if (externalAttachment === attachment) {
        externalAttachment = null;
      }
      if (!drain) {
        finish(false);
        return;
      }
      if (retired) return;
      retired = true;
      // Immediately cancel remote calls and subscriptions while keeping port1 open briefly
      // if an in-flight local `/api/remote/*` response is still draining back to the renderer.
      invokeDetachConnector();
      if (closed) return;
      retiringExternalAttachments.add(closeNow);
      cancelDrain = deps.delay(closeNow, RETIRED_EXTERNAL_ATTACHMENT_DRAIN_MS);
    };

    const wrappedPort1: BrokerRpcPort = {
      postMessage(message: unknown): void {
        if (closed || disposed) return;
        if (retired) {
          if (typeof message !== 'object' || message === null || (message as { kind?: unknown }).kind !== 'response') {
            return;
          }
        }
        try {
          rawMainPort.postMessage(message);
        } catch {
          finish(false);
        }
      },
      listen(events): () => void {
        if (closed) {
          return () => {};
        }
        if (activeListener !== null) {
          const prev = activeListener;
          activeListener = null;
          try {
            prev.detachRaw();
          } catch {
            // Ignore.
          }
        }
        const entry = {
          events,
          detachRaw: (): void => {},
          closeDelivered: false,
        };
        activeListener = entry;
        const detachRaw = rawMainPort.listen({
          onMessage(data: unknown): void {
            if (closed || retired || disposed || activeListener !== entry) return;
            entry.events.onMessage(data);
          },
          onClose(): void {
            if (activeListener === entry && !entry.closeDelivered) {
              entry.closeDelivered = true;
              try {
                entry.events.onClose();
              } catch {
                // Ignore listener errors during close.
              }
            }
            finish(false);
          },
        });
        if (activeListener !== entry || closed) {
          try {
            detachRaw();
          } catch {
            // Ignore.
          }
        } else {
          entry.detachRaw = detachRaw;
        }
        return () => {
          if (activeListener === entry) {
            activeListener = null;
            try {
              entry.detachRaw();
            } catch {
              // Ignore.
            }
          }
        };
      },
      close(): void {
        finish(false);
      },
    };

    const attachment: ExternalAttachment = {
      port1,
      retire,
      closeNow,
    };
    externalAttachment = attachment;

    try {
      const detach = connector.attachPort(wrappedPort1);
      detachConnector = typeof detach === 'function' ? detach : () => {};
      attachCompleted = true;
    } catch (error) {
      finish(false);
      closeQuietly(port2);
      deps.report({
        type: 'broker-failed',
        generation,
        reason: `external renderer refused the port: ${describe(error)}`,
      });
      return;
    }

    if (closed) {
      invokeDetachConnector();
      closeQuietly(port2);
      deps.report({
        type: 'broker-failed',
        generation,
        reason: 'external renderer closed the port during attach',
      });
      return;
    }

    try {
      deps.sendToRenderer(target, port2, generation);
    } catch (error) {
      finish(false);
      closeQuietly(port2);
      lastTarget = null;
      deps.report({ type: 'broker-failed', generation, reason: `renderer refused the port: ${describe(error)}` });
      return;
    }

    deps.report({ type: 'brokered', generation });
  }

  function attach(target: Target): void {
    if (disposed) return;
    lastTarget = target;
    if (externalConnector !== null) {
      attachExternal(target, externalConnector);
      return;
    }
    const live = ensureChild();
    if (live === null) {
      deps.report({
        type: 'broker-failed',
        generation,
        reason: spawnFailure ?? gaveUp ?? 'broker disposed',
      });
      return;
    }

    const { port1, port2 } = deps.createChannel();
    generation += 1;

    // CONTROL PANEL first, renderer second, and the order is the decision.
    //
    // If the renderer post fails after CONTROL PANEL has port1, closing port2 tells CONTROL PANEL
    // through its own `close` event and it releases the subscriptions that
    // handshake opened. The other order leaves the renderer holding a live port
    // to a process that never got its end — every call it makes then hangs until
    // its own deadline, with nothing on either side able to say why.
    try {
      live.sendPort(port1);
    } catch (error) {
      closeQuietly(port1);
      closeQuietly(port2);
      deps.report({ type: 'broker-failed', generation, reason: `control panel refused the port: ${describe(error)}` });
      // It could not take a port, so it is not going to answer one either. Kill
      // it and let `onExit` run the restart budget rather than inventing a
      // second recovery path here.
      const w = watch;
      if (w !== null && w.child === live && w.intent === null) {
        const row = record({
          k: 'intent',
          what: 'panel.stop',
          cause: 'main.port_refused',
          open: w.open,
          convs: w.convs,
          ...targetOf(w),
        });
        stopChild(w, { row, at: deps.now(), cause: 'main.port_refused' });
        return;
      }
      if (w?.intent != null) return;
      try {
        live.kill();
      } catch {
        // Never throw out of an ipcMain handler; the exit path owns what follows.
      }
      return;
    }

    try {
      deps.sendToRenderer(target, port2, generation);
    } catch (error) {
      // port1 is transferred and no longer ours to touch; port2 never left.
      closeQuietly(port2);
      lastTarget = null;
      deps.report({ type: 'broker-failed', generation, reason: `renderer refused the port: ${describe(error)}` });
      return;
    }

    deps.report({ type: 'brokered', generation });
  }

  return {
    attach,
    start(): void {
      ensureChild();
    },
    sendPresence(presence: Presence): void {
      if (child !== null && !disposed) pushPresence(child, presence);
    },
    sendPersonalCommand(command: PersonalCommand): boolean {
      if (child?.sendPersonalCommand === undefined || disposed) return false;
      // One that is on its way out would drop it.
      if (watch === null || watch.intent !== null || closing(watch)) return false;
      try {
        child.sendPersonalCommand(command);
        return true;
      } catch {
        // A channel that is gone means an exit is on its way.
        return false;
      }
    },
    generation: () => generation,
    running: () => child !== null,
    openTurns: () => watch?.open ?? 0,
    publishAppUpdate(state: unknown): void {
      appUpdateState = state;
      if (child !== null && !disposed) sendAppUpdate(child);
    },
    sendRemoteState(state: unknown): void {
      lastRemoteState = state;
      hasRemoteState = true;
      if (child !== null && !disposed) pushRemoteState(child);
    },
    sendBrowserEvent(event: AgentTabEvent): void {
      if (child === null || disposed) return;
      try {
        child.sendBrowserEvent?.(event);
      } catch {
        // A channel that is gone means an exit is on its way; the next child starts with every tab idle.
      }
    },
    openRemotePort(timeoutMs = DEFAULT_REMOTE_PORT_READY_TIMEOUT_MS): Promise<BrokerPort | null> {
      if (disposed) return Promise.resolve(null);
      const live = ensureChild();
      const liveWatch = watch;
      if (live === null || liveWatch === null || liveWatch.child !== live || live.sendRemotePort === undefined) {
        return Promise.resolve(null);
      }
      const effectiveTimeoutMs =
        Number.isFinite(timeoutMs) && timeoutMs >= 0 ? timeoutMs : DEFAULT_REMOTE_PORT_READY_TIMEOUT_MS;
      const portId = String(++nextRemotePortId);
      const { port1, port2 } = deps.createChannel();
      const maybeEmitter = port2 as unknown as {
        on?: (event: string, listener: () => void) => unknown;
        off?: (event: string, listener: () => void) => unknown;
      };

      return new Promise<BrokerPort | null>((resolve) => {
        let settled = false;
        let port2Closed = false;
        let cancelTimeout: (() => void) | null = null;
        let detachPendingClose = (): void => {};

        const settle = (ok: boolean): void => {
          if (settled) return;
          settled = true;
          pendingRemotePorts.delete(portId);
          if (cancelTimeout !== null) {
            const cancel = cancelTimeout;
            cancelTimeout = null;
            try {
              cancel();
            } catch {
              // Ignore timer cancel errors.
            }
          }
          detachPendingClose();
          detachPendingClose = () => {};

          if (!ok || disposed || watch !== liveWatch || child !== live || port2Closed) {
            closeQuietly(port2);
            resolve(null);
            return;
          }

          let detachOpenClose = (): void => {};
          if (typeof maybeEmitter.on === 'function') {
            const onOpenClose = (): void => {
              openRemotePorts.delete(port2);
              maybeEmitter.off?.('close', onOpenClose);
            };
            maybeEmitter.on('close', onOpenClose);
            detachOpenClose = () => {
              maybeEmitter.off?.('close', onOpenClose);
            };
          }
          openRemotePorts.set(port2, detachOpenClose);
          resolve(port2);
        };

        if (typeof maybeEmitter.on === 'function') {
          const onPendingClose = (): void => {
            port2Closed = true;
            settle(false);
          };
          maybeEmitter.on('close', onPendingClose);
          detachPendingClose = () => {
            maybeEmitter.off?.('close', onPendingClose);
          };
        }

        const pendingEntry: PendingRemotePort = {
          portId,
          watch: liveWatch,
          settle,
        };
        pendingRemotePorts.set(portId, pendingEntry);

        try {
          live.sendRemotePort!(port1, portId);
        } catch {
          closeQuietly(port1);
          settle(false);
          return;
        }

        if (!settled) {
          cancelTimeout = deps.delay(() => {
            settle(false);
          }, effectiveTimeoutMs);
        }
      });
    },
    setExternalRenderer(connector: ExternalRendererConnector | null): void {
      if (disposed) return;
      const prevConnector = externalConnector;
      if (prevConnector === null && connector === null) return;
      if (prevConnector === connector && connector !== null) {
        if (externalAttachment === null && lastTarget !== null && deps.isRendererAlive(lastTarget)) {
          attachExternal(lastTarget, connector);
        }
        return;
      }
      const prevAttachment = externalAttachment;
      externalAttachment = null;
      externalConnector = connector;
      if (prevAttachment !== null) {
        prevAttachment.retire(true);
      }
      if (connector !== null) {
        if (lastTarget !== null && deps.isRendererAlive(lastTarget)) {
          attachExternal(lastTarget, connector);
        }
      } else if (lastTarget !== null && deps.isRendererAlive(lastTarget)) {
        attach(lastTarget);
      }
    },
    async dispose(): Promise<void> {
      if (disposed) return;
      disposed = true;
      lastTarget = null;
      externalConnector = null;
      if (externalAttachment !== null) {
        externalAttachment.closeNow();
      }
      closeAllRetiringExternalAttachments();
      failAllPendingRemotePorts();
      closeAllRemotePorts();
      if (cancelRestart !== null) {
        cancelRestart();
        cancelRestart = null;
      }
      if (recovery !== null) {
        recovery.cancelEscalation();
        recovery = null;
      }
      const live = child;
      if (live === null) return;
      const w = watch;
      if (w !== null && w.child === live) {
        w.cancelTick?.();
        w.cancelTick = null;
      }
      // A stop already decided keeps its cause: a quit during its kill grace did not cause it.
      if (w !== null && w.child === live && w.intent === null) {
        const row = record({
          k: 'intent',
          what: 'panel.stop',
          cause: 'user.app_quit',
          open: w.open,
          convs: w.convs,
          ...targetOf(w),
        });
        w.intent = { row, at: deps.now(), cause: 'user.app_quit' };
      }

      // Registered BEFORE the kill, so a transport that reports the exit
      // synchronously cannot land between the two.
      const gone = new Promise<void>((resolve) => {
        exitWaiters.push(resolve);
      });
      live.kill();
      const cancelEscalation = deps.delay(() => {
        // `kill()` flips a flag the moment the signal is SENT, so only the exit
        // handler can answer "is it gone yet" — and `child` is nulled there.
        if (child !== null) live.forceKill();
      }, killGraceMs);
      // SIGKILL is not refusable, so an exit always follows. The cap is for a
      // transport that loses the event: app quit must not be held hostage by
      // CONTROL PANEL, and MAIN's own deadline would then have to kill the app outright.
      const cancelCap = deps.delay(() => {
        const waiters = exitWaiters;
        exitWaiters = [];
        for (const waiter of waiters) waiter();
      }, killGraceMs * 2);
      await gone;
      cancelEscalation();
      cancelCap();
    },
  };
}

interface PendingRemotePort {
  portId: string;
  watch: Watch;
  settle(ok: boolean): void;
}

interface ExternalAttachment {
  port1: BrokerPort;
  retire(drain: boolean): void;
  closeNow(): void;
}

interface Intent {
  /** The intent row, or null when the ledger did not take it. */
  row: string | null;
  at: number;
  cause: StopCause;
}

interface Watch {
  child: ControlPanelChild;
  /** Which fork this is: keeps one child's op ids apart from the next one's. */
  gen: number;
  spawnRow: string | null;
  spawnedAt: number;
  /** A message arrived since the last tick. */
  heard: boolean;
  everHeard: boolean;
  lastHeardAt: number;
  silentTicks: number;
  expectedAt: number;
  cancelTick: (() => void) | null;
  n: number;
  /** From the last pong: running turns and their conversations. */
  open: number;
  convs: string[];
  slow: SlowCall | null;
  /** Page calls already recorded as slow, by the host's sequence number. */
  slowCalls: Set<number>;
  /** Set while a `slow loop` row is open: when the silence began. */
  slowLoopSince: number | null;
  /** The conversations the dying panel said it cancels; null until it says so. */
  cancelled: string[] | null;
  intent: Intent | null;
  /** The child's Peek fills and Makes MAIN has not answered yet, each with its guest. */
  peekJobs: Set<{ guest: number }>;
  /** The child's 1Password calls MAIN has not answered yet, by id: its `mlx-onepassword-cancel` aborts one. */
  onePasswordCalls: Map<string, AbortController>;
}

/** The child said `mlx-closing`: its pending calls are already answered, so a reply to it reaches no one. */
function closing(w: Watch): boolean {
  return w.cancelled !== null;
}

/** The agent tabs' id of a child's op. */
function browserOpId(w: Watch, id: string): string {
  return `${String(w.gen)}/${id}`;
}

/** The `action` of a refused engine or app update message, for the log: at most 40 characters. */
function actionOf(value: unknown): string {
  const action = (value as Record<string, unknown>).action;
  const text = typeof action === 'string' ? action : action === undefined ? 'none' : typeof action;
  return text.slice(0, 40);
}

function isMissingFile(error: unknown): boolean {
  return typeof error === 'object' && error !== null && (error as { code?: unknown }).code === 'ENOENT';
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** What Show in Finder needs from Electron: the folders it may show files of, a file check, and the Finder call. */
export interface RevealDeps {
  downloadsDir(): string;
  /** A regular file, not a link, that exists now. */
  isFile(path: string): boolean;
  show(path: string): void;
  /** The Images page's pictures folder. */
  images?: {
    dir(): string;
    /** A folder, not a link, that exists now. */
    isFolder(path: string): boolean;
    /** Opens the folder itself. */
    open(path: string): void;
  };
}

export type RevealRefusal = 'shape' | 'place' | 'name' | 'missing';

const PICTURE_SUFFIXES = ['.png', '.jpg', '.webp'];

/** `2026-12-16`: a day's folder of the pictures folder. */
function isDayName(name: string): boolean {
  if (name.length !== 10) return false;
  for (let i = 0; i < name.length; i += 1) {
    const ch = name[i]!;
    if (i === 4 || i === 7 ? ch !== '-' : ch < '0' || ch > '9') return false;
  }
  return true;
}

/**
 * `path` when it names an existing `portato-debug-*.zip` directly in the Downloads folder, the pictures folder
 * (`folder`), or an existing picture in one of its days; else why not.
 */
export function revealTarget(
  path: string,
  deps: Pick<RevealDeps, 'downloadsDir' | 'isFile' | 'images'>,
): { ok: true; path: string; folder?: true } | { ok: false; why: RevealRefusal } {
  if (!isAbsolute(path) || normalize(path) !== path || path.includes('\u0000')) return { ok: false, why: 'shape' };
  if (deps.images !== undefined) {
    const { images } = deps;
    const pictures = resolve(images.dir());
    if (path === pictures) {
      return images.isFolder(path) ? { ok: true, path, folder: true } : { ok: false, why: 'missing' };
    }
    const day = dirname(path);
    if (dirname(day) === pictures) {
      const name = basename(path);
      if (!isDayName(basename(day)) || name.startsWith('.') || !PICTURE_SUFFIXES.some((end) => name.endsWith(end))) {
        return { ok: false, why: 'name' };
      }
      return images.isFolder(day) && deps.isFile(path) ? { ok: true, path } : { ok: false, why: 'missing' };
    }
  }
  if (dirname(path) !== resolve(deps.downloadsDir())) return { ok: false, why: 'place' };
  const name = basename(path);
  if (!name.startsWith('portato-debug-') || !name.endsWith('.zip') || name.length <= 'portato-debug-.zip'.length) {
    return { ok: false, why: 'name' };
  }
  return deps.isFile(path) ? { ok: true, path } : { ok: false, why: 'missing' };
}
