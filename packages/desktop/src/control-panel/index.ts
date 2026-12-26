/**
 * CONTROL PANEL: the dashboard runtime, in its own `utilityProcess`.
 *
 * ## Why this is a process
 *
 * Not for head-of-line blocking any more — `46524cfd` moved `DashboardDb` and
 * every synchronous route onto a `node:worker_threads` worker. Two reasons
 * survive it:
 *
 *  1. **Crash isolation.** An unhandled throw in dashboard code — a route
 *     handler, an ingest, the HF download client — must not take down the tray
 *     and the INFERENCE supervisor with it. In MAIN it would: the utilityProcess
 *     children die with their parent, so a dashboard bug would stop a model the
 *     user is mid-conversation with.
 *  2. **The download manager still blocks its own thread.** `listStagedFiles`
 *     runs one `statSync` per file over a recursive listing of a staging tree,
 *     and `realpathSync`/`lstatSync` bracket every publish. On a multi-GB
 *     checkpoint that is exactly the kind of block MAIN measured at 2960 ms of
 *     event-loop lag with the tray and the window chrome frozen through it.
 *
 * ## What this process must NOT do
 *
 * Link the native addon. `@mlx-node/dashboard` is addon-free — its only
 * `@mlx-node` dependency at runtime is `@mlx-node/agent/catalog`, a data leaf
 * with no imports at all — and `__test__/child-entries.test.ts` walks the import
 * graph from this file and probes a fresh process to keep it that way. The addon
 * belongs to INFERENCE alone; that split is the reason there are three processes.
 *
 * Nothing is decided here: `session.ts` holds the one rule (a new port replaces
 * the old), `lifecycle.ts` what is told to MAIN, and the runtime and the RPC host
 * come from `@mlx-node/dashboard`. No worker event ends this process: a stuck or
 * dead database worker is replaced inside the runtime.
 */

import { writeSync } from 'node:fs';

import {
  bindEventEmitterPort,
  createDashboardRuntime,
  createOpenCalls,
  createRemoteScopedRuntime,
  REMOTE_CONNECT_CALL_MS,
  serveRuntimeOverPort,
  type AgentTabEvent,
  type ApiResponse,
  type DashboardRuntime,
  type OnePasswordHelperReply,
  type OnePasswordHelperRequest,
  type PeekReply,
  type PeekRequest,
  type RemoteActionRequest,
} from '@mlx-node/dashboard';

import { createCliLauncher, type DesktopCliConfig } from '../cli-launcher.js';
import { createPanelBrowser, readBrowserEventMessage, readBrowserReplyMessage } from './browser-messages.js';
import {
  firstClosing,
  LEDGER_DIR_ENV,
  ONEPASSWORD_CALL_MESSAGE,
  ONEPASSWORD_CANCEL_MESSAGE,
  onRuntimeLifecycle,
  PEEK_CALL_CAP_MS,
  PEEK_CALL_MESSAGE,
  PEEK_KEPT_MESSAGE,
  pongOf,
  readAppEnds,
  readAppUpdatePost,
  readOnePasswordReplyPost,
  readPeekReplyPost,
  readPeekSavesPost,
  readPing,
  readRemotePortMessage,
  readRemoteReplyPost,
  readRemoteStatePost,
  REMOTE_CALL_MESSAGE,
  REMOTE_PORT_READY_MESSAGE,
  TRACE_DIR_ENV,
  WINDOWS_STORE_ENV,
} from './lifecycle.js';
import { NOTICE_MESSAGE } from './notice-messages.js';
import { createPersonalPort, readPersonalCommandMessage, readPowerMessage } from './personal-messages.js';
import { createControlPanelSession, type ControlPanelSession } from './session.js';
import { CONTROL_PANEL_PROCESS_EXIT_CAP_MS, CONTROL_PANEL_WORKER_SHUTDOWN_STEP_MS } from './shutdown-timings.js';

/**
 * `process.parentPort` in an Electron `utilityProcess`, structurally.
 *
 * Declared rather than imported from `electron`: this file needs one global that
 * Electron installs on `process`, not the module — and an `import` of that
 * specifier would make an addon-free entry look like an Electron one to the
 * import-graph test, for a type that is erased anyway.
 */
interface ParentPort {
  on(event: 'message', listener: (event: { data: unknown; ports: unknown[] }) => void): void;
  postMessage(message: unknown): void;
}

function logError(line: string): void {
  // stdout/stderr are async pipes; an exit right after a write truncates it, and
  // for a utilityProcess this line is the only diagnostic MAIN gets.
  writeSync(2, `${line}\n`);
}

const parentPort = (process as unknown as { parentPort?: ParentPort }).parentPort;
if (parentPort === undefined) {
  logError('[mlx] dist/control-panel/index.js must be forked as an Electron utilityProcess');
  process.exit(78);
}
const toMain: ParentPort = parentPort;

function post(message: unknown): void {
  try {
    toMain.postMessage(message);
  } catch {
    // MAIN is gone; the process is about to be.
  }
}

const calls = createOpenCalls();
let runtime: DashboardRuntime | null = null;
let session: ControlPanelSession | null = null;
/** Ports MAIN handed over before the session existed. */
const earlyPorts: unknown[] = [];
/** Remote Control client ports MAIN handed over before the session existed. */
const earlyRemotePorts: Array<{ port: unknown; portId: string }> = [];
/** MAIN's app update states that arrived before the runtime existed. */
const earlyAppUpdates: unknown[] = [];
/** MAIN's remote access states that arrived before the runtime existed. */
const earlyRemoteStates: unknown[] = [];
/** MAIN's late Peek saves that came before the runtime existed. */
const earlyPeekSaves: unknown[][] = [];
/** MAIN's agent tab events that arrived before the runtime existed. */
const earlyBrowserEvents: AgentTabEvent[] = [];

/** MAIN's agent tabs in Peek: one call per op, answered by MAIN or by the call's own timer. */
const browser = createPanelBrowser((message) => toMain.postMessage(message));

/** Personal's way to MAIN and back: the menu bar, the buttons of a notification, sleep and power. */
const personal = createPersonalPort(post);

const REMOTE_CALL_TIMEOUT_MS = 30_000;
/** A connect to a server whose token comes from 1Password may wait for Touch ID first. */
const REMOTE_CONNECT_TIMEOUT_MS = REMOTE_CONNECT_CALL_MS;
let nextRemoteCallId = 0;
let shuttingDown = false;
const pendingRemoteCalls = new Map<
  string,
  { resolve: (res: ApiResponse) => void; timer: ReturnType<typeof setTimeout> }
>();

function isApiResponseEnvelope(value: unknown): value is ApiResponse {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const v = value as Record<string, unknown>;
  if (typeof v.ok !== 'boolean' || typeof v.status !== 'number') return false;
  if (v.ok) return 'body' in v;
  return typeof v.code === 'string' && typeof v.message === 'string';
}

function sendRemoteCall(request: RemoteActionRequest): Promise<ApiResponse> {
  if (shuttingDown) {
    return Promise.resolve({
      ok: false,
      status: 503,
      code: 'E_UNAVAILABLE',
      message: 'Control panel is shutting down.',
    });
  }
  const id = String(++nextRemoteCallId);
  return new Promise<ApiResponse>((resolve) => {
    const timer = setTimeout(
      () => {
        if (!pendingRemoteCalls.delete(id)) return;
        resolve({
          ok: false,
          status: 504,
          code: 'E_TIMEOUT',
          message: 'Remote action timed out waiting for main process.',
        });
      },
      request.action === 'connect' ? REMOTE_CONNECT_TIMEOUT_MS : REMOTE_CALL_TIMEOUT_MS,
    );
    timer.unref();
    pendingRemoteCalls.set(id, { resolve, timer });
    try {
      toMain.postMessage({ type: REMOTE_CALL_MESSAGE, id, request });
    } catch {
      if (pendingRemoteCalls.delete(id)) {
        clearTimeout(timer);
        resolve({
          ok: false,
          status: 503,
          code: 'E_UNAVAILABLE',
          message: 'Main process channel is closed.',
        });
      }
    }
  });
}

/**
 * 1Password calls in flight through MAIN. The helper answers each one, or MAIN answers it `stopped` when the helper
 * goes; the cap only bounds the map if neither ever happens.
 */
const ONEPASSWORD_CALL_CAP_MS = 10 * 60_000;
let nextOnePasswordCallId = 0;
const pendingOnePasswordCalls = new Map<
  string,
  { resolve: (reply: unknown) => void; timer: ReturnType<typeof setTimeout> }
>();

/**
 * `signal` aborting tells MAIN nobody waits for the call (`mlx-onepassword-cancel`); MAIN's answer, `timed-out` for a
 * read the helper had not started, still settles it. Aborted before it is sent, it is answered so with no message.
 */
function sendOnePasswordCall(request: OnePasswordHelperRequest, signal?: AbortSignal): Promise<unknown> {
  const stopped = (message: string): OnePasswordHelperReply => ({ kind: 'stopped', message });
  if (shuttingDown) return Promise.resolve(stopped('Control panel is shutting down.'));
  if (signal?.aborted === true)
    return Promise.resolve({ kind: 'code', code: 'timed-out' } satisfies OnePasswordHelperReply);
  const id = String(++nextOnePasswordCallId);
  const cancel = (): void => {
    if (!pendingOnePasswordCalls.has(id)) return;
    try {
      toMain.postMessage({ type: ONEPASSWORD_CANCEL_MESSAGE, id });
    } catch {
      // The channel is gone: MAIN answers nothing more, and the cap or the exit settles the call.
    }
  };
  return new Promise<unknown>((resolve) => {
    const settle = (reply: unknown): void => {
      signal?.removeEventListener('abort', cancel);
      resolve(reply);
    };
    const timer = setTimeout(() => {
      if (pendingOnePasswordCalls.delete(id)) settle(stopped('1Password did not answer.'));
    }, ONEPASSWORD_CALL_CAP_MS);
    timer.unref();
    pendingOnePasswordCalls.set(id, { resolve: settle, timer });
    try {
      toMain.postMessage({ type: ONEPASSWORD_CALL_MESSAGE, id, request });
    } catch {
      if (pendingOnePasswordCalls.delete(id)) {
        clearTimeout(timer);
        settle(stopped('Main process channel is closed.'));
      }
      return;
    }
    signal?.addEventListener('abort', cancel, { once: true });
  });
}

function failAllPendingOnePasswordCalls(message: string): void {
  const entries = [...pendingOnePasswordCalls.values()];
  pendingOnePasswordCalls.clear();
  for (const entry of entries) {
    clearTimeout(entry.timer);
    entry.resolve({ kind: 'stopped', message } satisfies OnePasswordHelperReply);
  }
}

/** Peek sign-in calls in flight through MAIN, each answered within {@link PEEK_CALL_CAP_MS}. */
let nextPeekCallId = 0;
const pendingPeekCalls = new Map<string, { resolve: (reply: unknown) => void; timer: ReturnType<typeof setTimeout> }>();

function sendPeekCall(request: PeekRequest): Promise<unknown> {
  const failed: PeekReply = { kind: 'refused', code: 'failed' };
  if (shuttingDown) return Promise.resolve(failed);
  const id = String(++nextPeekCallId);
  return new Promise<unknown>((resolve) => {
    const timer = setTimeout(() => {
      if (pendingPeekCalls.delete(id)) resolve({ kind: 'refused', code: 'timed-out' } satisfies PeekReply);
    }, PEEK_CALL_CAP_MS);
    timer.unref();
    pendingPeekCalls.set(id, { resolve, timer });
    try {
      toMain.postMessage({ type: PEEK_CALL_MESSAGE, id, request });
    } catch {
      if (pendingPeekCalls.delete(id)) {
        clearTimeout(timer);
        resolve(failed);
      }
    }
  });
}

/** Answers each call MAIN still runs with no reply: a save or make 1Password may finish is lost, not failed. */
function failAllPendingPeekCalls(): void {
  const entries = [...pendingPeekCalls.values()];
  pendingPeekCalls.clear();
  for (const entry of entries) {
    clearTimeout(entry.timer);
    entry.resolve(null);
  }
}

function failAllPendingRemoteCalls(message: string): void {
  const entries = [...pendingRemoteCalls.values()];
  pendingRemoteCalls.clear();
  for (const entry of entries) {
    clearTimeout(entry.timer);
    entry.resolve({
      ok: false,
      status: 503,
      code: 'E_UNAVAILABLE',
      message,
    });
  }
}

function applyAppUpdate(state: unknown): void {
  if (runtime === null) {
    earlyAppUpdates.push(state);
    return;
  }
  if (!runtime.setAppUpdate(state)) logError('[mlx] dropped an app update state of unknown shape');
}

function applyRemoteState(state: unknown): void {
  if (runtime === null) {
    earlyRemoteStates.push(state);
    return;
  }
  if (!runtime.setRemoteState(state)) logError('[mlx] dropped a remote state of unknown shape');
}

function applyPeekSaves(saves: unknown[]): void {
  if (runtime === null) {
    earlyPeekSaves.push(saves);
    return;
  }
  void runtime.addPeekSaves(saves);
}

function applyBrowserEvent(event: AgentTabEvent): void {
  if (shuttingDown) return;
  if (runtime === null) {
    earlyBrowserEvents.push(event);
    return;
  }
  browser.event(event);
}

function attachPort(port: unknown): void {
  if (session === null) {
    earlyPorts.push(port);
    return;
  }
  session.attach(bindEventEmitterPort(port as Parameters<typeof bindEventEmitterPort>[0]));
}

function closeRawPort(port: unknown): void {
  try {
    (port as { close?: () => void }).close?.();
  } catch {
    // Peer already gone during shutdown.
  }
}

function attachRemotePort(port: unknown, portId: string): void {
  if (shuttingDown) {
    closeRawPort(port);
    post({ type: REMOTE_PORT_READY_MESSAGE, portId, ok: false });
    return;
  }
  if (session === null) {
    earlyRemotePorts.push({ port, portId });
    return;
  }
  let ok = false;
  try {
    ok = session.attachRemote(bindEventEmitterPort(port as Parameters<typeof bindEventEmitterPort>[0]));
  } catch (error: unknown) {
    logError(`[mlx] failed to attach remote port: ${error instanceof Error ? error.message : String(error)}`);
    closeRawPort(port);
    ok = false;
  }
  post({ type: REMOTE_PORT_READY_MESSAGE, portId, ok });
}

// First, before the runtime: MAIN's ping must be answered from this thread alone, from the first tick on.
toMain.on('message', (event) => {
  const ping = readPing(event.data);
  if (ping !== null) {
    post(pongOf(ping.n, runtime, calls, Date.now()));
    return;
  }
  const update = readAppUpdatePost(event.data);
  if (update === 'invalid') {
    logError('[mlx] dropped an app update message of unknown shape');
    return;
  }
  if (update !== undefined) {
    applyAppUpdate(update.state);
    return;
  }
  const remoteState = readRemoteStatePost(event.data);
  if (remoteState === 'invalid') {
    logError('[mlx] dropped a remote state message of unknown shape');
    return;
  }
  if (remoteState !== undefined) {
    applyRemoteState(remoteState.state);
    return;
  }
  const remoteReply = readRemoteReplyPost(event.data);
  if (remoteReply === 'invalid') {
    logError('[mlx] dropped a remote reply message of unknown shape');
    return;
  }
  if (remoteReply !== undefined) {
    const pending = pendingRemoteCalls.get(remoteReply.id);
    if (pending !== undefined) {
      pendingRemoteCalls.delete(remoteReply.id);
      clearTimeout(pending.timer);
      pending.resolve(
        isApiResponseEnvelope(remoteReply.response)
          ? remoteReply.response
          : {
              ok: false,
              status: 500,
              code: 'E_INTERNAL',
              message: 'Invalid remote control reply from main process.',
            },
      );
    }
    return;
  }
  const browserReply = readBrowserReplyMessage(event.data);
  if (browserReply === 'invalid') {
    logError('[mlx] dropped a browser reply message of unknown shape');
    return;
  }
  if (browserReply !== null) {
    browser.reply(browserReply.id, browserReply.reply, browserReply.admitted, browserReply.tab);
    return;
  }
  const browserEvent = readBrowserEventMessage(event.data);
  if (browserEvent === 'invalid') {
    logError('[mlx] dropped a browser event message of unknown shape');
    return;
  }
  if (browserEvent !== null) {
    applyBrowserEvent(browserEvent.event);
    return;
  }
  const onePasswordReply = readOnePasswordReplyPost(event.data);
  if (onePasswordReply === 'invalid') {
    logError('[mlx] dropped a 1password reply message of unknown shape');
    return;
  }
  if (onePasswordReply !== undefined) {
    const pending = pendingOnePasswordCalls.get(onePasswordReply.id);
    if (pending !== undefined) {
      pendingOnePasswordCalls.delete(onePasswordReply.id);
      clearTimeout(pending.timer);
      pending.resolve(onePasswordReply.reply);
    }
    return;
  }
  const peekSaves = readPeekSavesPost(event.data);
  if (peekSaves === 'invalid') {
    logError('[mlx] dropped a peek saves message of unknown shape');
    return;
  }
  if (peekSaves !== undefined) {
    applyPeekSaves(peekSaves.saves);
    return;
  }
  const peekReply = readPeekReplyPost(event.data);
  if (peekReply === 'invalid') {
    logError('[mlx] dropped a peek reply message of unknown shape');
    return;
  }
  if (peekReply !== undefined) {
    const pending = pendingPeekCalls.get(peekReply.id);
    if (pending !== undefined) {
      pendingPeekCalls.delete(peekReply.id);
      clearTimeout(pending.timer);
      pending.resolve(peekReply.reply);
    }
    return;
  }
  const presence = readPowerMessage(event.data);
  if (presence === 'invalid') {
    logError('[mlx] dropped a power message of unknown shape');
    return;
  }
  if (presence !== null) {
    if (!shuttingDown) personal.presence(presence);
    return;
  }
  const command = readPersonalCommandMessage(event.data);
  if (command === 'invalid') {
    logError('[mlx] dropped a personal command message of unknown shape');
    return;
  }
  if (command !== null) {
    if (!shuttingDown) personal.command(command);
    return;
  }
  const remotePortMsg = readRemotePortMessage(event.data);
  if (remotePortMsg === 'invalid') {
    logError('[mlx] dropped a remote port message of unknown shape');
    const strayPort = event.ports.at(0);
    if (strayPort !== undefined) closeRawPort(strayPort);
    return;
  }
  if (remotePortMsg !== null) {
    const remotePort = event.ports.at(0);
    if (remotePort === undefined) {
      logError('[mlx] dropped a remote port message without a transferred port');
      post({ type: REMOTE_PORT_READY_MESSAGE, portId: remotePortMsg.portId, ok: false });
      return;
    }
    attachRemotePort(remotePort, remotePortMsg.portId);
    return;
  }
  if (event.data !== null) return;
  const port = event.ports.at(0);
  // Every other message MAIN sends carries a port; one that does not is not a
  // handshake, and dropping it is better than tearing down the live session.
  if (port === undefined) return;
  attachPort(port);
});

const closing = firstClosing();

/** Close the runtime, then leave. Reached only from a signal. */
function teardown(code: number): void {
  shuttingDown = true;
  earlyBrowserEvents.splice(0);
  failAllPendingRemoteCalls('Control panel is shutting down.');
  browser.close();
  failAllPendingOnePasswordCalls('Control panel is shutting down.');
  failAllPendingPeekCalls();
  for (const entry of earlyRemotePorts.splice(0)) {
    closeRawPort(entry.port);
    post({ type: REMOTE_PORT_READY_MESSAGE, portId: entry.portId, ok: false });
  }
  // Before anything async: MAIN keeps the list even when the close below never finishes.
  const note = closing(runtime);
  if (note !== null) post(note);
  // `runtime.close()` spends up to one worker deadline draining ingest, then a
  // SECOND worker deadline closing SQLite/terminating the thread. The enclosing
  // cap includes both sequential phases plus cleanup margin; MAIN's still-larger
  // broker grace is the next backstop.
  const cap = setTimeout(() => process.exit(code), CONTROL_PANEL_PROCESS_EXIT_CAP_MS);
  cap.unref();
  void (session?.close() ?? Promise.resolve())
    .catch((error: unknown) => {
      logError(
        `[mlx] dashboard runtime did not close cleanly: ${error instanceof Error ? error.message : String(error)}`,
      );
    })
    .then(() => {
      process.exit(code);
    });
}

const windowsStore = process.env[WINDOWS_STORE_ENV] === '1';
const cli =
  !windowsStore && process.env.MLX_DESKTOP_CLI
    ? createCliLauncher(JSON.parse(process.env.MLX_DESKTOP_CLI) as DesktopCliConfig)
    : undefined;

/** The Chat page's Install action: the app's own `mlx agent update`. */
function agentInstaller(launcher: NonNullable<typeof cli>): () => Promise<void> {
  return () => launcher.runAgentUpdate();
}
runtime = createDashboardRuntime({
  prepareDelegation: cli ? () => cli.prepare() : undefined,
  traceDir: process.env[TRACE_DIR_ENV],
  genui: () => import('@mlx-node/genui'),
  chat: {
    ...(cli ? { installAgent: agentInstaller(cli) } : {}),
    appEnds: readAppEnds(process.env[LEDGER_DIR_ENV]),
    // MAIN never holds a turn count older than the turn itself.
    onBusyChange: () => post(pongOf(0, runtime, calls, Date.now())),
  },
  // One budget per sequential worker phase. The process/broker/app caps are
  // derived from this in `shutdown-timings.ts`.
  shutdownTimeoutMs: CONTROL_PANEL_WORKER_SHUTDOWN_STEP_MS,
  // The Engine page's Start / Stop; MAIN's broker checks the message and drives the supervisor.
  engineControl: (action) => post({ type: 'mlx-engine', action }),
  // What the person should know while they look elsewhere; MAIN decides which device tells them.
  noticeControl: (event) => post({ type: NOTICE_MESSAGE, event }),
  // Personal tells the menu bar its state and hears a press there or on a notification.
  personal: personal.port,
  // The window's Restart, Check, Download and seen; MAIN's broker checks the message and asks the updater.
  appUpdateControl: (action) => post({ type: 'mlx-app-update', action }),
  // The export sheet's Show in Finder; MAIN's broker checks the path and the file before Finder opens.
  revealControl: (path) => post({ type: 'mlx-reveal', path }),
  // Gmail's sign-in: MAIN's broker checks that the page is Google's before the browser opens it.
  gmailControl: (message) => post({ type: 'mlx-gmail', ...message }),
  // iMessage's setup: MAIN's broker checks that the URL is one of the three macOS privacy panes before opening it.
  imessageControl: (message) => post({ type: 'mlx-imessage', ...message }),
  // Remote Access actions; MAIN's broker forwards to RemoteManager and replies on the parent port.
  remoteControl: (request) => sendRemoteCall(request),
  // Chat and Work drive agent tabs in Peek; MAIN checks every op before it touches a page.
  browserControl: browser.control,
  // 1Password's Connect and Remove; MAIN's broker relays each to the 1Password helper and back.
  onePasswordControl: (request, signal) => sendOnePasswordCall(request, signal),
  // Peek sign-in's fill, Cancel and Clear; MAIN's broker hands each to its coordinator and replies on the parent port.
  peekControl: (request) => sendPeekCall(request),
  // The Password book took a login 1Password saved; MAIN keeps it for the next Control Panel until it hears this.
  peekKept: (place) => post({ type: PEEK_KEPT_MESSAGE, ...place }),
  // A worker restart is told to MAIN; it never ends this process or a turn.
  onLifecycle: (event) => onRuntimeLifecycle(event, post, () => runtime?.busyConversations().length ?? 0, logError),
});

for (const state of earlyAppUpdates.splice(0)) applyAppUpdate(state);
for (const state of earlyRemoteStates.splice(0)) applyRemoteState(state);
for (const saves of earlyPeekSaves.splice(0)) applyPeekSaves(saves);
for (const event of earlyBrowserEvents.splice(0)) applyBrowserEvent(event);

session = createControlPanelSession({
  runtime,
  remoteRuntime: createRemoteScopedRuntime(runtime),
  serve: (served, port) => serveRuntimeOverPort(served, port, { calls }),
});
for (const port of earlyPorts.splice(0)) attachPort(port);
for (const entry of earlyRemotePorts.splice(0)) attachRemotePort(entry.port, entry.portId);

for (const signal of ['SIGTERM', 'SIGINT'] as const) {
  process.on(signal, () => {
    teardown(0);
  });
}
