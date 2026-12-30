/**
 * Everything the INFERENCE sidecar decides, with no `@mlx-node/lm` and no
 * Electron in it.
 *
 * `index.ts` beside this file is the entry the supervisor forks, and importing
 * it maps the 233 MB native addon into the importing process — which puts it out
 * of reach of every plain Node test, and out of reach of any test that is allowed
 * to run on a machine with no GPU. So the entry is reduced to "construct the real
 * host, hand it to `runSidecar`" and every rule that could be wrong lives here,
 * against an interface a stub can satisfy. Same split as `www.ts` vs
 * `protocol.ts` and `state.ts` vs `child-utility.ts`.
 *
 * The contract implemented here is the one documented on `ChildToSupervisor` in
 * `src/main/supervisor/types.ts` and demonstrated by
 * `__test__/fixtures/sidecar.mjs`.
 */

import { randomBytes } from 'node:crypto';

import { familyDataFor } from '@mlx-node/lm/family-data';
import { AGENT_HOST_THINKING } from '@mlx-node/server/host/agent-thinking';
import { parseMaxCacheDisk } from '@mlx-node/server/host/cache-disk';
import { startModelField } from '@mlx-node/server/host/desktop-endpoint';
import {
  inferenceSettingsPath,
  readCacheDiskSettingSync,
  readStandbySettingSync,
} from '@mlx-node/server/host/inference-settings';
import { SERVER_CLOSE_MS } from '@mlx-node/server/supervision';

import { EXIT_STARTUP_FAILED, STARTUP_FAILURE_PREFIX } from './exit-codes.js';
import { parseFingerprintList, QUARANTINED_ENV, TURN_JOURNAL_ENV } from './turn-journal.js';

// Re-exported so existing importers keep working; the definition and the rule
// about who else may read it live in exit-codes.ts.
export { EXIT_STARTUP_FAILED };

/**
 * Where the sidecar binds. See {@link sidecarHostOptions} for what the entry
 * actually passes.
 *
 * `port: 0` is the load-bearing part. `createInferenceHost` treats an omitted
 * port as "pick one for me" and calls `pickFreePort()`, which binds, reads the
 * port, closes, and hands it back for the real listen to use — racy by its own
 * docstring, and a lost race here is an EADDRINUSE at launch that no user can
 * act on. `0` binds an ephemeral port and the host reads the real one back off
 * the socket, so the URL it reports is the socket's own answer rather than a
 * prediction.
 *
 * `host` is pinned rather than left to the default for a different reason: the
 * supervisor refuses a handshake URL that is not loopback (`isLoopbackHttpUrl`),
 * because that is the cheapest way to make it poll something that answers `ok`
 * while the sidecar is dead. Binding loopback is what makes that check pass by
 * construction instead of by luck.
 */
export const SIDECAR_HOST_OPTIONS = Object.freeze({ port: 0, host: '127.0.0.1' });

/**
 * How long the inference host may drain HTTP requests before aborting them.
 *
 * Kept explicit at the process seam rather than relying on the server package's
 * default: MAIN's supervisor must allow this whole interval PLUS the SSD cache
 * flush `InferenceHost.close()` runs after it (`INFERENCE_KILL_GRACE_MS`).
 */
export const SIDECAR_HOST_CLOSE_TIMEOUT_MS = SERVER_CLOSE_MS;

/**
 * A fresh secret for one sidecar process.
 *
 * 32 bytes from the CSPRNG. Not derived from the pid, the port or the clock:
 * all three are observable by any local process, and a token an attacker can
 * recompute is worse than no token because it also switches CORS off and makes
 * the surface look protected.
 */
export function newSidecarAuthToken(): string {
  return randomBytes(32).toString('base64url');
}

/**
 * What the entry passes to `createInferenceHost`.
 *
 * A loopback bind is NOT a closed door. Every local process on the machine can
 * reach the port, and so can JavaScript on any page the user's browser happens
 * to be showing — `fetch('http://127.0.0.1:<port>/v1/messages')` from a hostile
 * page is an ordinary cross-origin request, and the pre-auth default of
 * `Access-Control-Allow-Origin: *` made the reply readable to it. The token is
 * what makes that request a 401; the server's own CORS default then follows the
 * auth posture and stops sending the wildcard at all.
 *
 * A NEW token per call, per process. The startup handshake gives it to MAIN,
 * whose only use is the tray's copy-connect-command items. The token must never
 * enter renderer RPC, public snapshots, the `info` reply, or supervisor traces.
 * The supervisor polls unauthenticated `/health`.
 */
export function sidecarHostOptions(
  env: NodeJS.ProcessEnv = process.env,
  cacheDisk: string = 'auto',
  standby = false,
): SidecarHostOptions {
  const turnJournal = turnJournalFromEnv(env);
  return {
    ...SIDECAR_HOST_OPTIONS,
    authToken: newSidecarAuthToken(),
    hostKind: 'desktop',
    allowEmpty: true,
    persistPagedCache: { byDefault: true },
    persistWholePrompt: true,
    cacheDisk,
    standby,
    thinkingTokenBudget: AGENT_HOST_THINKING.tokenBudget,
    thinkingCycleGuard: AGENT_HOST_THINKING.cycleGuard,
    thinkingEndText: AGENT_HOST_THINKING.endText,
    thinkingLevels: AGENT_HOST_THINKING.levels,
    uncappedOutput: true,
    ...(turnJournal !== null ? { turnJournal } : {}),
  };
}

/** `InferenceHostOptions.turnJournal`, restated for the reason {@link SidecarHost} gives. */
export interface SidecarTurnJournal {
  dir: string;
  quarantined: ReadonlySet<string>;
}

export interface SidecarHostOptions {
  port: number;
  host: string;
  authToken: string;
  hostKind: 'desktop';
  /** The engine runs with no model too: the first download reaches it through `POST /v1/models/refresh`. */
  allowEmpty: true;
  /**
   * The paged KV disk cache: on unless `MLX_PERSIST_PAGED_CACHE` in this
   * process's env says otherwise. `InferenceHostOptions.persistPagedCache`,
   * restated for the reason {@link SidecarHost} gives.
   */
  persistPagedCache: { flag?: boolean; byDefault: boolean };
  /** A turn of the cold tier families writes the whole prompt. `InferenceHostOptions.persistWholePrompt`. */
  persistWholePrompt: boolean;
  /**
   * The SSD state tiers' quota, as the native `--max-cache-disk` text
   * (`auto`, `0`, or a byte count): `sidecarCacheDiskSetting()` hands this the
   * value saved in the app's shared settings file. `auto` when none was saved.
   */
  cacheDisk: string;
  /** The chat model stays in memory while nobody uses it: {@link sidecarStandbySetting}. */
  standby: boolean;
  /**
   * The engine runs the app's agents: Messages thinking gets the agent hosts'
   * budget, cycle guard and end text (`AGENT_HOST_THINKING`).
   */
  thinkingTokenBudget: number;
  thinkingCycleGuard: boolean;
  thinkingEndText: string;
  /** The family thinking levels (`AGENT_HOST_THINKING.levels`). */
  thinkingLevels: boolean;
  /** The app's Max output tokens setting decides how long a reply is, not the model family. */
  uncappedOutput: true;
  turnJournal?: SidecarTurnJournal;
}

/**
 * The journal MAIN forced into this child's env at fork time. Absent when the
 * entry is run by hand: no journal, no refusal.
 */
export function turnJournalFromEnv(env: NodeJS.ProcessEnv): SidecarTurnJournal | null {
  const dir = env[TURN_JOURNAL_ENV];
  if (dir === undefined || dir === '') return null;
  return { dir, quarantined: parseFingerprintList(env[QUARANTINED_ENV] ?? '') };
}

/** Whether the app saved Standby as on, from the same file. */
export function sidecarStandbySetting(path: string = inferenceSettingsPath()): boolean {
  return readStandbySettingSync(path);
}

/** The model that Standby loads first: the one of the last message that the app sent. */
export async function sidecarStandbyModel(models: SidecarHost['models']): Promise<string | null> {
  return (await startModelField(endpointModels(models))).startModel ?? null;
}

/** The saved SSD state-cache limit the desktop engine starts with. */
export interface SidecarCacheDiskSetting {
  /** The host's `cacheDisk` option: `auto`, `0`, or a decimal byte count. */
  cacheDisk: string;
  /** Why the shared file could not be used and the value is `auto`; null when clean or absent. */
  problem: string | null;
}

/**
 * The limit the app saved, in the host's `cacheDisk` form. The same shared
 * settings file the Control Panel writes is read here at startup; a missing
 * file is the host default (`auto`), and a file that cannot be read, parsed or
 * validated falls back to `auto` with the reason for the entry to log.
 */
export function sidecarCacheDiskSetting(path: string = inferenceSettingsPath()): SidecarCacheDiskSetting {
  const saved = readCacheDiskSettingSync(path);
  if (saved.problem !== null) return { cacheDisk: 'auto', problem: saved.problem };
  try {
    return { cacheDisk: parseMaxCacheDisk(saved.cacheDisk), problem: null };
  } catch (error) {
    const why = error instanceof Error ? error.message : String(error);
    return { cacheDisk: 'auto', problem: `The cache limit in ${path} could not be used: ${why}` };
  }
}

/**
 * The slice of `InferenceHost` this module uses.
 *
 * Restated rather than imported: the type lives in `@mlx-node/server/host`,
 * whose module graph value-imports `@mlx-node/lm`. Importing it even for a type
 * would put an `import` of that specifier in this file, one character away from
 * becoming a value import — and `__test__/child-entries.test.ts` reads these
 * files and forbids exactly that.
 */
export interface SidecarHost {
  /** Connectable base URL, from the bound socket. */
  url: string;
  port: number;
  modelsDir: string;
  /** Null only while there is no model at all. */
  boundModel: string | null;
  /** The list now: a refresh replaces it. */
  readonly models: readonly {
    name: string;
    path: string;
    modelType: string;
    base: string;
    variant: string;
    format: 'gguf' | 'mlx';
    supportsImages: boolean;
    reasoningEfforts?: readonly { readonly value: string; readonly label: string; readonly default?: true }[];
  }[];
  logDir: string | null;
  /** Sets Standby, and loads the chat model in the background when it is on. */
  wake(on: boolean): void;
  close(opts?: { timeoutMs?: number }): Promise<void>;
}

/** The endpoint file's `models[]`, field by field: the host's entries carry more than the file may hold. */
export function endpointModels(models: SidecarHost['models']): {
  name: string;
  path: string;
  base: string;
  variant: string;
  format: 'gguf' | 'mlx';
  modelType: string;
  kind: 'chat' | 'decision';
  images: boolean;
  reasoningEfforts?: { value: string; label: string; default?: true }[];
}[] {
  return models.map(({ name, path, base, variant, format, modelType, supportsImages, reasoningEfforts }) => ({
    name,
    path,
    base,
    variant,
    format,
    modelType,
    kind: familyDataFor(modelType)?.kind === 'decision' ? 'decision' : 'chat',
    images: supportsImages,
    ...(reasoningEfforts !== undefined
      ? {
          reasoningEfforts: reasoningEfforts.map(({ value, label, default: isDefault }) => ({
            value,
            label,
            ...(isDefault === true ? { default: true as const } : {}),
          })),
        }
      : {}),
  }));
}

/**
 * The parent end of the control channel, normalised across the two transports
 * `ChildTransport` can be built on.
 */
export interface ParentChannel {
  post(message: unknown): void;
  onMessage(listener: (message: unknown) => void): void;
}

/** The `process` members {@link resolveParentChannel} reads. See there for why both exist. */
export interface ChannelProcess {
  /** Electron `utilityProcess` only. Its `message` listener receives `{ data }`. */
  parentPort?:
    | {
        postMessage(message: unknown): void;
        on(event: 'message', listener: (event: { data: unknown }) => void): void;
      }
    | undefined;
  /** `child_process.fork` only. Its `message` listener receives the raw value. */
  send?: ((message: unknown) => void) | undefined;
  on(event: 'message', listener: (message: unknown) => void): void;
}

/**
 * Pick the channel this process was actually started with.
 *
 * Both transports are real: `utilityProcess` is production and `child_process`
 * is the escape hatch if the GPU watchdog (ml-explore/mlx#3267) turns out to
 * fire inside a utilityProcess after all — Phase 0 did not reproduce it, which
 * is not the same as ruling it out. The sidecar has to run unchanged under
 * either, so the choice is made here rather than baked in.
 *
 * `parentPort` wins when both are present. It is the one that exists only in a
 * utilityProcess, so preferring it can never mis-detect; a preference the other
 * way would depend on `process.send` being absent under Electron, which is a
 * property of Electron's internals rather than of anything documented.
 */
export function resolveParentChannel(proc: ChannelProcess): ParentChannel {
  const parentPort = proc.parentPort;
  if (parentPort !== undefined) {
    return {
      post: (message) => {
        parentPort.postMessage(message);
      },
      onMessage: (listener) => {
        parentPort.on('message', (event) => {
          listener(event.data);
        });
      },
    };
  }
  if (typeof proc.send === 'function') {
    return {
      // Called as a method, never detached: `process.send` reads `this` for the
      // IPC channel, and a captured reference invoked bare throws.
      post: (message) => {
        proc.send?.(message);
      },
      onMessage: (listener) => {
        proc.on('message', listener);
      },
    };
  }
  // Running the sidecar by hand (`node dist/inference/index.js`) is a legitimate
  // way to reproduce a wedge in a terminal, and it must not crash on the first
  // `post`. It simply has nobody to talk to.
  throw new NoParentChannelError();
}

/** No IPC channel: this process was not forked by anything. */
export class NoParentChannelError extends Error {
  constructor() {
    super('no parent IPC channel (neither process.parentPort nor process.send)');
    this.name = 'NoParentChannelError';
  }
}

/**
 * Whether a `createHost` rejection means "retrying can never help".
 *
 * Structural (`name`), deliberately NOT `instanceof`: the class lives in
 * `@mlx-node/server/host`, whose module graph value-imports `@mlx-node/lm` —
 * the addon this file is forbidden from mapping (see the module docstring).
 * The class sets `this.name` in its constructor, so the string is stable.
 *
 * Only a models folder that is a link to a missing target qualifies
 * (`ModelsDirUnavailableError`, a disk that is not connected); an empty one is
 * served. An unclassified rejection — a locked `responses.db`, a schema-init
 * failure, an I/O error — may clear on its own, so it exits 1 and the
 * supervisor's bounded crash retries apply.
 */
export function isPermanentStartupFailure(error: unknown): boolean {
  return error instanceof Error && error.name === 'ModelsDirUnavailableError';
}

/*
 * ---------------------------------------------------------------------------
 * Request handling
 * ---------------------------------------------------------------------------
 */

/**
 * Answer one request the supervisor sent over the control channel. Rejects for a
 * malformed or unknown payload — never guesses.
 *
 * The ops are deliberately not "anything the HTTP API can do". The sidecar's HTTP
 * port is the inference surface and the Control Panel window reaches it directly;
 * this channel exists for the things a *supervisor* needs and an HTTP client cannot
 * get — what was discovered on disk.
 *
 * - `{ op: 'info' }` — url, port, models dir and log dir, settled at startup, and the bound model now.
 * - `{ op: 'models' }` — the models under the models dir as of the last scan, alphabetical.
 * - `{ op: 'wake' }` — the supervisor saw a serving `/health`: Standby may load its model now. Answers at once.
 */
export async function handleSidecarRequest(host: SidecarHost, payload: unknown): Promise<unknown> {
  if (typeof payload !== 'object' || payload === null) {
    throw new Error(`malformed request payload (${payload === null ? 'null' : typeof payload})`);
  }
  const request = payload as { op?: unknown };
  switch (request.op) {
    case 'info':
      return {
        url: host.url,
        port: host.port,
        modelsDir: host.modelsDir,
        boundModel: host.boundModel,
        logDir: host.logDir,
      };
    case 'models':
      // Projected field by field rather than passed through. Every reply crosses
      // a structured clone, and `DiscoveredModel` carries a `preset` whose shape
      // is the server package's business — a non-clonable member added there
      // would break this channel with an error naming neither side.
      return host.models.map((model) => ({ name: model.name, path: model.path, modelType: model.modelType }));
    case 'wake':
      // The switch can have changed after the host read it, and before the Control Panel could reach the host.
      host.wake(sidecarStandbySetting());
      return {};
    default:
      throw new Error(`unknown op ${JSON.stringify(request.op)}`);
  }
}

/*
 * ---------------------------------------------------------------------------
 * The run loop
 * ---------------------------------------------------------------------------
 */

export interface SidecarDeps {
  channel: ParentChannel;
  /** Build the real host, which calls `onModelsChanged` after each refresh. Rejecting is fatal — see {@link runSidecar}. */
  createHost(onModelsChanged: () => Promise<void>): Promise<SidecarHost>;
  /**
   * Publish private CLI discovery after listening, and again after each refresh; release only after the host closes.
   * Any of the returned functions removes the newest file of this process.
   */
  publishEndpoint?(url: string, models: SidecarHost['models'], modelsDir: string): Promise<() => Promise<void>>;
  /**
   * The bearer token `createHost` was configured with.
   *
   * It travels with the ready handshake because the URL alone is not a
   * capability any more: every inference route is gated, so a client handed
   * only the URL gets 401 for everything. MAIN keeps it in memory to hand to
   * whoever the user points at this server. CLI discovery also stores it in a
   * user-only endpoint file; it is never logged, and remains absent from the
   * `info` reply, which the supervisor stores per generation.
   */
  authToken: string;
  /**
   * Register the graceful-stop handler. `utilityProcess.kill()` is SIGTERM on
   * POSIX and takes no argument, so SIGTERM is the only stop signal that reaches
   * a sidecar in production; the entry also wires SIGINT so a hand-run
   * reproduction answers Ctrl-C the same way.
   */
  onStopSignal(handler: () => void): void;
  /**
   * One line to stderr, written SYNCHRONOUSLY.
   *
   * stdout/stderr are async pipes under both transports and an exit right after a
   * write truncates it. For the failures below the line is the only diagnostic
   * that reaches the supervisor's crash report at all.
   */
  logError(line: string): void;
  exit(code: number): void;
}

/**
 * Run the sidecar until it is told to stop.
 *
 * Resolves once the host is up and the handshake has been posted; the process
 * stays alive on the host's own handles after that. It does NOT resolve on
 * shutdown — `deps.exit` ends the process.
 *
 * A `createHost` rejection exits immediately instead of waiting out the
 * supervisor's 60 s readiness budget. The exit code is classified: a
 * permanent startup failure (see {@link isPermanentStartupFailure}) is
 * `EXIT_STARTUP_FAILED`, which the supervisor will not retry; anything else
 * exits 1 and stays inside the supervisor's bounded crash-restart policy,
 * because a transient rejection (a locked `responses.db`, an I/O hiccup) is
 * exactly what those retries exist for.
 */
export async function runSidecar(deps: SidecarDeps): Promise<void> {
  const { channel } = deps;
  let host: SidecarHost | null = null;
  let stopping = false;
  let releaseEndpoint: (() => Promise<void>) | undefined;
  // One write of the endpoint file at a time, each with the list as it is when its turn comes, so an older list never
  // lands last. The stop waits for the write in progress: a release that ran before it would leave the file behind.
  let published: Promise<void> = Promise.resolve();
  const publish = (live: SidecarHost): Promise<void> => {
    const write = published.then(async () => {
      if (!stopping) releaseEndpoint = await deps.publishEndpoint?.(live.url, live.models, live.modelsDir);
    });
    published = write.catch(() => undefined);
    return write;
  };

  const stop = (): void => {
    if (stopping) return;
    stopping = true;
    void (async () => {
      const unclean = (error: unknown): void =>
        deps.logError(`[mlx] inference host did not close cleanly: ${describe(error)}`);
      // `close()` disposes the verbose logger, the HTTP server and the paged-config
      // temp root. The temp root is the only one of the three that outlives this
      // process, so skipping it leaves work for the next host's startup sweep.
      await host?.close({ timeoutMs: SIDECAR_HOST_CLOSE_TIMEOUT_MS }).catch(unclean);
      await published;
      await releaseEndpoint?.().catch(unclean);
      // 0 on purpose, and it is NOT read as success: the supervisor decides
      // clean-vs-crash from the intent it recorded before the kill, precisely
      // because `utilityProcess.kill()` reports 0 either way.
      deps.exit(0);
    })();
  };
  deps.onStopSignal(stop);

  // Installed BEFORE the host exists. The supervisor does not send a request
  // until it has seen a serving `/health`, so this cannot normally fire early —
  // but a request that arrives anyway gets an honest failure instead of being
  // dropped into a promise the caller waits out.
  channel.onMessage((raw: unknown) => {
    const request = parseSupervisorMessage(raw);
    if (request === null) return;
    const { id, payload } = request;
    if (host === null) {
      channel.post({ kind: 'mlx:response', id, ok: false, error: 'inference host is not up yet' });
      return;
    }
    void handleSidecarRequest(host, payload).then(
      (value) => {
        channel.post({ kind: 'mlx:response', id, ok: true, value });
      },
      (error: unknown) => {
        channel.post({ kind: 'mlx:response', id, ok: false, error: describe(error) });
      },
    );
  });

  const fail = (error: unknown): void => {
    deps.logError(`${STARTUP_FAILURE_PREFIX}${describe(error)}`);
    deps.exit(isPermanentStartupFailure(error) ? EXIT_STARTUP_FAILED : 1);
  };
  // Before `host` is set, the first publish is still ahead and reads the new list itself.
  const onModelsChanged = async (): Promise<void> => {
    if (host === null) return;
    try {
      await publish(host);
    } catch (error) {
      deps.logError(`[mlx] the endpoint file still holds the old model list: ${describe(error)}`);
      throw error;
    }
  };
  let started: SidecarHost;
  try {
    started = await deps.createHost(onModelsChanged);
  } catch (error) {
    fail(error);
    return;
  }
  if (stopping) {
    // The stop arrived while the host was still coming up, so `stop()` found
    // nothing to close and has already exited. Close what appeared anyway: a
    // `deps.exit` that does not end the process (a test, or a future caller)
    // would otherwise be left holding a listening socket it can no longer reach,
    // and announcing readiness for a process on its way out is worse.
    await started.close({ timeoutMs: SIDECAR_HOST_CLOSE_TIMEOUT_MS }).catch((error: unknown) => {
      deps.logError(`[mlx] inference host did not close cleanly: ${describe(error)}`);
    });
    return;
  }
  host = started;
  try {
    await publish(started);
  } catch (error) {
    // A stop closes the host and exits by itself.
    if (stopping) return;
    await started.close({ timeoutMs: SIDECAR_HOST_CLOSE_TIMEOUT_MS }).catch(() => undefined);
    fail(error);
    return;
  }
  if (stopping) return;

  // `started.url` and nothing derived from it. The host built this string from
  // `server.address().port` — the socket's own answer — and the supervisor polls
  // `/health` on exactly what arrives here, so any adjustment made in passing
  // would point the readiness probe at a port nothing is listening on.
  channel.post({ kind: 'mlx:ready', url: started.url, authToken: deps.authToken });
}

/** `SupervisorToChild`, parsed rather than cast. Anything else is ignored. */
function parseSupervisorMessage(raw: unknown): { id: number; payload: unknown } | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const message = raw as { kind?: unknown; id?: unknown; payload?: unknown };
  if (message.kind !== 'mlx:request' || typeof message.id !== 'number') return null;
  return { id: message.id, payload: message.payload };
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
