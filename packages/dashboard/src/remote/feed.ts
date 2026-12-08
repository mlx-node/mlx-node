/**
 * The desktop app's Remote Access state, as MAIN last posted it: the Control Panel keeps the last valid snapshot,
 * answers `GET /api/remote/state` with it when running outside MAIN's control handler, and pushes each changed
 * snapshot onto the live channel.
 */

import {
  DEFAULT_CLOUDFLARE_STATE,
  DEFAULT_REMOTE_PORT,
  isRemoteState,
  PQ_TLS_GROUP,
  type RemoteState,
} from './types.js';

export interface RemoteFeed {
  current(): RemoteState | null;
  update(raw: unknown): boolean;
  subscribe(listener: (state: RemoteState) => void): () => void;
}

/** Valid unavailable RemoteState for environments without the desktop MAIN remote manager. */
export function defaultUnavailableRemoteState(): RemoteState {
  return {
    available: false,
    isRemoteSession: false,
    deviceKind: process.platform === 'darwin' ? 'mac' : 'device',
    host: {
      mode: 'off',
      running: false,
      port: DEFAULT_REMOTE_PORT,
      boundPort: null,
      hostName: '',
      advertiseMdns: false,
      hostId: '',
      addresses: [],
      certFingerprint256: '',
      shortCode: '',
      pqGroup: PQ_TLS_GROUP,
      identityAlgorithm: 'ML-DSA-65',
      activePairing: null,
      pairRequests: [],
      devices: [],
      activeConnections: 0,
      error: null,
    },
    active: {
      mode: 'local',
      status: 'disconnected',
      hostId: null,
      hostName: null,
      hostAddress: null,
      pqGroup: null,
      error: null,
      localProxyUrl: null,
    },
    discovered: [],
    savedHosts: [],
    discovering: false,
    outgoingPair: null,
    cloudflare: { ...DEFAULT_CLOUDFLARE_STATE },
  };
}

/** Keeps the latest validated `RemoteState`, deduplicates identical JSON snapshots, and notifies subscribers. */
export function createRemoteFeed(): RemoteFeed {
  let state: RemoteState | null = null;
  let lastSerialized: string | null = null;
  const listeners = new Set<(state: RemoteState) => void>();

  return {
    current(): RemoteState | null {
      return state;
    },
    update(raw: unknown): boolean {
      if (!isRemoteState(raw)) return false;
      const serialized = JSON.stringify(raw);
      if (serialized === lastSerialized) return true;
      const next = JSON.parse(serialized) as RemoteState;
      state = next;
      lastSerialized = serialized;
      for (const listener of Array.from(listeners)) {
        try {
          listener(next);
        } catch {
          // A listener fault must not stop delivery to the others.
        }
      }
      return true;
    },
    subscribe(listener: (state: RemoteState) => void): () => void {
      listeners.add(listener);
      if (state !== null) {
        try {
          listener(state);
        } catch {
          // A listener fault must not prevent returning the unsubscribe handle.
        }
      }
      return () => {
        listeners.delete(listener);
      };
    },
  };
}
