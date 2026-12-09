/**
 * Scopes a host `RpcRuntime` before attaching an incoming Remote Control client port.
 *
 * Remote clients may operate the host's dashboard and browse host folders (`/api/remote/fs`), but cannot mutate
 * or inspect the host's own remote-access configuration, open Finder on the host, initiate interactive Gmail OAuth
 * on the host, or receive the host's private `{ type: 'remote' }` live state (such as active pairing PINs).
 */

import { splitSegments } from '../api/dispatch.js';
import { failure, type ApiResponse } from '../api/errors.js';
import { NO_REVEAL } from '../export/types.js';
import type { RpcRuntime } from '../rpc/host.js';
import type { ApiCall } from '../runtime.js';

export function createRemoteScopedRuntime(runtime: RpcRuntime): RpcRuntime {
  const scoped: RpcRuntime = {
    async call(apiCall: ApiCall, signal?: AbortSignal): Promise<ApiResponse> {
      let url: URL;
      try {
        url = new URL(apiCall.path, 'http://localhost');
      } catch {
        return failure('E_BAD_REQUEST', `Malformed request path ${apiCall.path}`);
      }
      if (url.origin !== 'http://localhost') {
        return failure('E_BAD_REQUEST', `Malformed request path ${apiCall.path}`);
      }
      const segments = splitSegments(url.pathname);

      // Block all /api/remote/* endpoints except the host directory browser /api/remote/fs.
      if (segments[0] === 'api' && segments[1] === 'remote') {
        const isRemoteFs = segments.length === 3 && segments[2] === 'fs';
        if (!isRemoteFs) {
          return failure('E_FORBIDDEN', 'Remote access settings can only be changed on the host device.');
        }
      }

      // Reveal in Finder operates on the host desktop and is unavailable remotely.
      if (segments.length === 3 && segments[0] === 'api' && segments[1] === 'app' && segments[2] === 'reveal') {
        return failure('E_UNAVAILABLE', 'Reveal in Finder is not available from a remote session.', NO_REVEAL);
      }

      // Gmail OAuth sign-in actions require interactive browser sign-in on the host Mac.
      if (
        apiCall.method === 'POST' &&
        segments[0] === 'api' &&
        segments[1] === 'gmail' &&
        ((segments.length === 3 && (segments[2] === 'connect' || segments[2] === 'allow-send')) ||
          (segments.length === 4 && segments[2] === 'connect' && (segments[3] === 'open' || segments[3] === 'cancel')))
      ) {
        return failure('E_FORBIDDEN', 'Gmail sign-in must be completed directly on the host Mac.');
      }

      const invoke = runtime.callLocal ?? runtime.call;
      const res = await invoke.call(runtime, apiCall, signal);

      // Mask `canReveal` on POST /api/sessions/:id/export (leaving /export/scan and /export/check/* untouched).
      if (
        apiCall.method === 'POST' &&
        segments.length === 4 &&
        segments[0] === 'api' &&
        segments[1] === 'sessions' &&
        segments[3] === 'export' &&
        res.ok &&
        typeof res.body === 'object' &&
        res.body !== null &&
        !Array.isArray(res.body) &&
        'canReveal' in res.body
      ) {
        return {
          ...res,
          body: { ...(res.body as Record<string, unknown>), canReveal: false },
        };
      }

      return res;
    },
    subscribe(jobId, listener) {
      return runtime.subscribe(jobId, listener);
    },
    watchLive(listener) {
      const watch = runtime.watchLocalLive ?? runtime.watchLive;
      return watch.call(runtime, (event) => {
        if (event.type === 'remote') return;
        listener(event);
      });
    },
  };

  if (runtime.watchChat !== undefined) {
    const watchChat = runtime.watchChat.bind(runtime);
    scoped.watchChat = (scope, send) => watchChat(scope, send);
  }
  if (runtime.watchSystemOne !== undefined) {
    const watchSystemOne = runtime.watchSystemOne.bind(runtime);
    scoped.watchSystemOne = (jobId, listener) => watchSystemOne(jobId, listener);
  }

  return scoped;
}
