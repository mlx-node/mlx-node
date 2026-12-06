/**
 * CONTROL PANEL's half of the connection: serve the dashboard runtime on whichever port
 * MAIN last brokered.
 *
 * The runtime outlives every port. A window reload mints a fresh
 * `MessageChannelMain` (see `src/main/broker.ts`), so this process can be handed
 * a second port while it is still serving the first. Nothing reliably closes the
 * old port for us: the RPC host only learns about a peer going away through the
 * port's own `close` event, and a renderer that navigated does not always produce
 * one.
 *
 * That matters because a subscription registered by the old port stays on the
 * download manager, which lives for the life of the process — one leaked
 * listener per reload, each still receiving progress for a job nobody is
 * watching. So `attach` replaces rather than adds: subscriptions are released
 * immediately, while old calls keep their response path only until cancellation
 * is acknowledged or already-started work reports its real result.
 *
 * Electron-free: an `RpcPort` is whatever `bindEventEmitterPort` /
 * `bindEventTargetPort` returns, so the tests drive this over a real
 * `node:worker_threads` MessageChannel with the real `serveRuntimeOverPort`.
 */

import { serveRuntimeOverPort, type RpcPort, type RpcRuntime } from '@mlx-node/dashboard';

/** What the session needs of `DashboardRuntime` — the two RPC members plus shutdown. */
export interface ControlPanelSessionRuntime extends RpcRuntime {
  close(): Promise<void>;
}

export interface ControlPanelSessionOptions {
  runtime: ControlPanelSessionRuntime;
  /**
   * Optional restricted runtime for incoming Remote Control client ports
   * (e.g. `createRemoteScopedRuntime(runtime)`). Falls back to `runtime` when omitted.
   */
  remoteRuntime?: RpcRuntime;
  /**
   * Test seam. Defaults to `serveRuntimeOverPort`, which is what makes only
   * `call`, `subscribe` and `watchLive` reachable over the port — `close`, `drain` and
   * `ingestNow` stay this process's, because a renderer that could close the
   * runtime it is rendering is not a feature.
   */
  serve?: (runtime: RpcRuntime, port: RpcPort) => () => void;
}

export interface ControlPanelSession {
  /** Serve on `port`, retiring and draining whatever was being served before. */
  attach(port: RpcPort): void;
  /**
   * Serve an additional concurrent remote client on `port` without disturbing the
   * local renderer port or other remote ports. Returns `false` (and closes `port`)
   * when the session is already shutting down.
   */
  attachRemote(port: RpcPort): boolean;
  /** How many ports have been attached. */
  generation(): number;
  /**
   * Release the current port and all remote ports, then close the runtime. Idempotent.
   *
   * The runtime's own `close()` drains in-flight downloads before it ends the
   * database worker — that is what keeps a SIGTERM from orphaning a partial,
   * potentially multi-GB `.staging` tree — so this is worth awaiting on the way
   * out rather than letting the process be killed under it.
   */
  close(): Promise<void>;
}

export function createControlPanelSession(options: ControlPanelSessionOptions): ControlPanelSession {
  const serve = options.serve ?? serveRuntimeOverPort;
  let release: (() => void) | null = null;
  const remoteReleases = new Set<() => void>();
  let generation = 0;
  let closing: Promise<void> | null = null;

  function releaseCurrent(): void {
    const current = release;
    release = null;
    if (current === null) return;
    try {
      current();
    } catch {
      // Disposing a serve whose port the peer already closed must not stop the
      // next one from being installed.
    }
  }

  function releaseAllRemotes(): void {
    const remotes = [...remoteReleases];
    remoteReleases.clear();
    for (const cleanup of remotes) {
      try {
        cleanup();
      } catch {
        // One misbehaving remote port must not block teardown of the others.
      }
    }
  }

  return {
    attach(port: RpcPort): void {
      if (closing !== null) {
        // Shutting down. Serving a port now would register subscriptions on a
        // runtime that is being drained, and answer calls against a database
        // that is about to close.
        port.close();
        return;
      }
      releaseCurrent();
      generation += 1;
      release = serve(options.runtime, port);
    },
    attachRemote(port: RpcPort): boolean {
      if (closing !== null) {
        try {
          port.close();
        } catch {
          // Closing a port whose peer is already gone is the normal shutdown race.
        }
        return false;
      }
      const targetRuntime = options.remoteRuntime ?? options.runtime;
      let removed = false;
      let disposeServed: (() => void) | null = null;
      const cleanup = (): void => {
        if (removed) return;
        removed = true;
        remoteReleases.delete(cleanup);
        const fn = disposeServed;
        disposeServed = null;
        if (fn === null) return;
        try {
          fn();
        } catch {
          // Disposing a serve whose port the peer already closed must not break teardown.
        }
      };
      const trackedPort: RpcPort = {
        postMessage(message: unknown): void {
          port.postMessage(message);
        },
        listen(events): () => void {
          return port.listen({
            onMessage(data: unknown): void {
              events.onMessage(data);
            },
            onClose(): void {
              removed = true;
              remoteReleases.delete(cleanup);
              disposeServed = null;
              events.onClose();
            },
          });
        },
        close(): void {
          removed = true;
          remoteReleases.delete(cleanup);
          disposeServed = null;
          port.close();
        },
      };
      remoteReleases.add(cleanup);
      try {
        const releaseRemote = serve(targetRuntime, trackedPort);
        if (removed) {
          try {
            releaseRemote();
          } catch {
            // Peer closed synchronously while installing the serve.
          }
        } else {
          disposeServed = releaseRemote;
        }
      } catch (err) {
        removed = true;
        remoteReleases.delete(cleanup);
        try {
          port.close();
        } catch {
          // Ignore secondary close failure.
        }
        throw err;
      }
      return true;
    },
    generation: () => generation,
    close(): Promise<void> {
      closing ??= (async () => {
        releaseCurrent();
        releaseAllRemotes();
        await options.runtime.close();
      })();
      return closing;
    },
  };
}
