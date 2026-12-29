/**
 * Scopes a host `RpcRuntime` before attaching an incoming Remote Control client port.
 *
 * Remote clients may operate the host's dashboard and browse host folders (`/api/remote/fs`), but cannot mutate
 * or inspect the host's own remote-access configuration, open Finder on the host, initiate interactive Gmail OAuth
 * on the host, change its iMessage switches (Chat, Work and Personal) or whether Personal reads GitHub, reach the host's
 * 1Password at all (not by a Check of a web search key linked from 1Password, nor by Chat work they start or send words
 * into, which uses such a key only when the host already read it and fills no login), delete the data of Personal (its
 * reset route refuses a peer itself), use voice input (its routes refuse a peer themselves), or receive the host's
 * private `{ type: 'remote' }` live state (such as active pairing PINs).
 *
 * The switches of a Gmail account are not among these: a peer turns mail on or off for Chat, Work and Personal alike.
 */

import { splitSegments } from '../api/dispatch.js';
import { failure, type ApiResponse } from '../api/errors.js';
import { NO_REVEAL } from '../export/types.js';
import type { RpcRuntime } from '../rpc/host.js';
import type { ApiCall, DashboardRuntime } from '../runtime.js';

/** The host runtime a peer reaches: its peer entry marks each call as a peer's (`ApiRequest.peer`). */
export type PeerRuntime = RpcRuntime & Pick<DashboardRuntime, 'callPeer'>;

/** `:id/reveal` and `reveal-folder` under `/api/images`: both open Finder on the host. */
function isImageReveal(rest: readonly string[]): boolean {
  return (rest.length === 1 && rest[0] === 'reveal-folder') || (rest.length === 2 && rest[1] === 'reveal');
}

export function createRemoteScopedRuntime(runtime: PeerRuntime): RpcRuntime {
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

      // 1Password asks for approval on the host's screen and answers for the host's accounts: never from a peer.
      if (segments[0] === 'api' && segments[1] === 'onepassword') {
        return failure('E_FORBIDDEN', '1Password can only be set up on the host Mac.');
      }

      // Reveal in Finder operates on the host desktop and is unavailable remotely.
      if (segments.length === 3 && segments[0] === 'api' && segments[1] === 'app' && segments[2] === 'reveal') {
        return failure('E_UNAVAILABLE', 'Reveal in Finder is not available from a remote session.', NO_REVEAL);
      }
      if (segments[0] === 'api' && segments[1] === 'images' && isImageReveal(segments.slice(2))) {
        return failure('E_UNAVAILABLE', 'Show in Finder is not available from a remote session.', NO_REVEAL);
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

      // Whether Personal reads GitHub is chosen on the host, as with iMessage. Mail is not: see above.
      if (segments[0] === 'api' && segments[1] === 'github' && segments[2] === 'switches') {
        return failure('E_FORBIDDEN', 'This GitHub setting can only be changed on the host device.');
      }

      // Host-only iMessage actions (TCC permissions, switches, remote-control config, mirror sync, chat previews,
      // outbound send) cannot be invoked from a remote peer.
      if (
        segments[0] === 'api' &&
        segments[1] === 'imessage' &&
        ((apiCall.method === 'POST' &&
          segments.length === 4 &&
          segments[2] === 'permissions' &&
          (segments[3] === 'open' || segments[3] === 'prompt')) ||
          (apiCall.method === 'PUT' &&
            segments.length === 3 &&
            (segments[2] === 'switches' || segments[2] === 'remote-control')) ||
          (apiCall.method === 'POST' && segments.length === 3 && segments[2] === 'sync') ||
          (apiCall.method === 'GET' && segments.length === 3 && segments[2] === 'chats') ||
          (apiCall.method === 'POST' &&
            segments.length === 7 &&
            segments[2] === 'conversations' &&
            segments[4] === 'drafts' &&
            segments[6] === 'send'))
      ) {
        return failure('E_FORBIDDEN', 'This iMessage action can only be performed on the host Mac.');
      }

      // A body the peer's side could not send is refused here, before any handler runs: a handler with no body to
      // read would otherwise act on the call.
      if (apiCall.bodyError !== undefined) return failure('E_BAD_REQUEST', apiCall.bodyError);

      // Every call goes through the peer entry, which every handler sees as `ApiRequest.peer`: Chat work a peer starts
      // or gives words to asks 1Password nothing, and a peer's Check of a linked key is refused.
      const res = await runtime.callPeer(apiCall, signal);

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
    scoped.watchChat = (scope, send) => watchChat(scope, send, 'peer');
  }
  if (runtime.watchSystemOne !== undefined) {
    const watchSystemOne = runtime.watchSystemOne.bind(runtime);
    scoped.watchSystemOne = (jobId, listener) => watchSystemOne(jobId, listener);
  }
  if (runtime.watchImages !== undefined) {
    const watchImages = runtime.watchImages.bind(runtime);
    scoped.watchImages = (listener) => watchImages(listener);
  }

  return scoped;
}
