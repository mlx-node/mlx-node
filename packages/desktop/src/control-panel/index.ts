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
  serveRuntimeOverPort,
  type ApiResponse,
  type DashboardRuntime,
  type RemoteActionRequest,
} from '@mlx-node/dashboard';

import { createCliLauncher, type DesktopCliConfig } from '../cli-launcher.js';
import { createPanelBrowser, readBrowserEventMessage, readBrowserReplyMessage } from './browser-messages.js';
import {
  firstClosing,
  LEDGER_DIR_ENV,
  onRuntimeLifecycle,
  pongOf,
  readAppEnds,
  readAppUpdatePost,
  readPing,
  readRemotePortMessage,
  readRemoteReplyPost,
  readRemoteStatePost,
  REMOTE_CALL_MESSAGE,
  REMOTE_PORT_READY_MESSAGE,
  WINDOWS_STORE_ENV,
} from './lifecycle.js';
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

/** MAIN's agent tabs in Peek: one call per op, answered by MAIN or by the call's own timer. */
const browser = createPanelBrowser((message) => toMain.postMessage(message));

const REMOTE_CALL_TIMEOUT_MS = 30_000;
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
    const timer = setTimeout(() => {
      if (!pendingRemoteCalls.delete(id)) return;
      resolve({
        ok: false,
        status: 504,
        code: 'E_TIMEOUT',
        message: 'Remote action timed out waiting for main process.',
      });
    }, REMOTE_CALL_TIMEOUT_MS);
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
    browser.event(browserEvent.event);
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
  failAllPendingRemoteCalls('Control panel is shutting down.');
  browser.close();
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
  // The window's Restart, Check, Download and seen; MAIN's broker checks the message and asks the updater.
  appUpdateControl: (action) => post({ type: 'mlx-app-update', action }),
  // The export sheet's Show in Finder; MAIN's broker checks the path and the file before Finder opens.
  revealControl: (path) => post({ type: 'mlx-reveal', path }),
  // Gmail's sign-in: MAIN's broker checks that the page is Google's before the browser opens it.
  gmailControl: (message) => post({ type: 'mlx-gmail', ...message }),
  // Remote Access actions; MAIN's broker forwards to RemoteManager and replies on the parent port.
  remoteControl: (request) => sendRemoteCall(request),
  // Chat and Work drive agent tabs in Peek; MAIN checks every op before it touches a page.
  browserControl: browser.control,
  // A worker restart is told to MAIN; it never ends this process or a turn.
  onLifecycle: (event) => onRuntimeLifecycle(event, post, () => runtime?.busyConversations().length ?? 0, logError),
});

for (const state of earlyAppUpdates.splice(0)) applyAppUpdate(state);
for (const state of earlyRemoteStates.splice(0)) applyRemoteState(state);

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
