/**
 * This Mac's Cloudflare relay: sign-in (browser or API token), deploy into the user's account, the host connector's
 * lifecycle, the redeploy when the shipped relay source changes, and turning it off.
 */

import { createHash, randomBytes } from 'node:crypto';
import type { Duplex } from 'node:stream';

import type { CloudflareState, CloudflareStatus, DeviceKind } from '@mlx-node/dashboard';

import { deviceKindNoun } from '../device-kind.js';
import {
  allowInsecureRelay,
  formatCloudflareAddress,
  newRelayKey,
  relayHostName,
  type RelayEndpoint,
} from '../relay/address.js';
import type { RelaySocketConnector } from '../relay/connect.js';
import {
  createRelayHostConnector,
  type RelayConnectionMeta,
  type RelayHostConnector,
  type RelayHostStatus,
} from '../relay/host-connector.js';
import { RELAY_SOURCE } from '../relay/worker/relay-source.js';
import {
  CLOUDFLARE_KEYCHAIN_TEXT,
  CloudflareWriteError,
  type CloudflareRelayConfig,
  type CloudflareSecrets,
  type RemoteStore,
} from '../store.js';
import {
  CloudflareApiError,
  createWorkersSubdomain,
  deleteRelayScript,
  enableScriptSubdomain,
  findCloudflareAccount,
  getWorkersSubdomain,
  listCloudflareAccounts,
  relayScriptExists,
  uploadRelayScript,
  type CloudflareAccount,
  type CloudflareApi,
} from './api.js';
import {
  CLOUDFLARE_REDIRECT_URI,
  cloudflareAuthUrl,
  cloudflareRedirectUri,
  cloudflareRevokeTarget,
  cloudflareTokenTemplateUrl,
  CloudflareOAuthError,
  exchangeCloudflareCode,
  newCloudflarePkce,
  refreshCloudflareToken,
  revokeCloudflareToken,
  startCloudflareLoopback,
  type CloudflareLoopback,
  type CloudflareTokens,
} from './oauth.js';

/** Dates past 2026-04-07 also have the runtime answer a WebSocket close frame by itself. */
export const RELAY_COMPATIBILITY_DATE = '2026-04-07';
export const RELAY_VERSION = createHash('sha256')
  .update(RELAY_COMPATIBILITY_DATE)
  .update('\n')
  .update(RELAY_SOURCE)
  .digest('hex')
  .slice(0, 16);

export const BROWSER_WAIT_MS = 10 * 60_000;
const TOKEN_REFRESH_MARGIN_MS = 60_000;
/** After this, a relay that still refuses the new key is an error, not a new name still spreading. */
export const WARMING_LIMIT_MS = 15 * 60_000;
const CODE_MIGRATION_TAG_MISMATCH = 10079;
const SUBDOMAIN_TRIES = 3;
/** The waits before the second and third try of a turn off's revoke. */
const REVOKE_WAITS_MS = [1_000, 3_000];
/** On quit, the longest wait for the revokes, code exchanges and held refreshes still in flight. */
export const DISPOSE_DRAIN_MS = 3_000;
/**
 * On quit, the longest wait for a refresh of the saved sign-in and its write: once Cloudflare answers, the saved refresh
 * token is spent, and a launch with only that one must sign in again.
 */
export const ROTATION_DRAIN_MS = 10_000;

export const SHARING_OFF_TEXT = 'Pick a sharing mode first.';
export const NO_OAUTH_TEXT = 'This build cannot sign in to Cloudflare in the browser. Use an API token instead.';
export const BUSY_TEXT = 'Cloudflare setup is already running.';
export const NO_ACCOUNT_TEXT = 'This Cloudflare sign-in has no account Portato can use.';
export const SIGN_IN_CANCELLED_TEXT = 'Cloudflare sign-in was cancelled.';
export const SIGN_IN_TIMED_OUT_TEXT = 'Cloudflare sign-in timed out. Try again.';
export function relayKeyRefusedText(kind: DeviceKind): string {
  return `The relay turned down this ${deviceKindNoun(kind)}. Try again to update it.`;
}
export const DELETE_FAILED_TEXT = 'Portato could not delete the relay from Cloudflare. Try again.';
export const SIGN_IN_TO_TURN_OFF_TEXT = 'Sign in to Cloudflare again to turn off the relay.';
export const NOT_PICKING_TEXT = 'There is no Cloudflare account to pick right now.';
export const UNKNOWN_ACCOUNT_TEXT = 'Pick one of the Cloudflare accounts this sign-in can reach.';
function relayAccountText(config: CloudflareRelayConfig): string {
  return `Sign in to the Cloudflare account that holds this relay (${config.accountName || config.accountId}).`;
}
export const KEYCHAIN_TEXT = CLOUDFLARE_KEYCHAIN_TEXT;
export const KEYS_UNREADABLE_TEXT =
  "Portato cannot read the relay's keys from the keychain. Unlock it, then try again.";
function workerLeftText(account: CloudflareAccount, scriptName: string): string {
  return `Portato could not save the relay or remove its Worker, so delete ${scriptName} from your Cloudflare account (${storedAccountName(account)}).`;
}

/**
 * A first setup takes over a Worker of this name, so two devices of one account must not share it: 16 hex characters
 * of the host id. The name stays a DNS label of at most 63 characters, as workers.dev needs.
 */
export function relayScriptName(hostId: string): string {
  return `portato-relay-${hostId.slice(0, 16).toLowerCase()}`;
}

export function nextUtcMidnight(now: number): number {
  const d = new Date(now);
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate() + 1);
}

function sha256Hex(value: string): string {
  return createHash('sha256').update(value, 'utf8').digest('hex');
}

const MAX_ACCOUNT_NAME_CHARS = 256;

/**
 * The account name as the store reads it back (1 to 256 characters, none a control character). A name it refuses
 * drops the saved relay at the next launch, and its sign-in then reads as left behind and is ended.
 */
function storedAccountName(account: CloudflareAccount): string {
  let name = '';
  for (const char of account.name) {
    const code = char.charCodeAt(0);
    if (code < 0x20 || code === 0x7f) continue;
    if (name.length + char.length > MAX_ACCOUNT_NAME_CHARS) break;
    name += char;
  }
  return name === '' ? account.id : name;
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

class Cancelled extends Error {}
class OtherAccount extends Error {}

type Phase = 'idle' | 'browser' | 'deploying' | 'picking' | 'connecting';

export type CloudflareCredentials = { auth: 'oauth'; oauth: CloudflareTokens } | { auth: 'token'; apiToken: string };

export interface CloudflareCredentialSource {
  /** Credentials that work now, refreshing an OAuth sign-in near its end; null when only a new sign-in helps. */
  get(): Promise<CloudflareCredentials | null>;
  /**
   * The newest tokens of the saved sign-in, with no call to Cloudflare: rotated ones whose write failed, since the
   * refresh token on disk is spent, else the ones in these secrets read from the store.
   */
  savedOAuth(secrets: CloudflareSecrets | null): CloudflareTokens | null;
  /** Writes rotated tokens whose write failed, with no call to Cloudflare; rejects as that write does. */
  saveRotation(): Promise<void>;
}

/** The saved relay and its secrets, with the store revision they were read at. */
interface SavedRelay {
  config: CloudflareRelayConfig;
  secrets: CloudflareSecrets;
  revision: number;
}

/**
 * The saved Cloudflare credentials. Cloudflare rotates the refresh token on every refresh and ends the sign-in when
 * one is used twice, so concurrent callers share one refresh, and a refresh saves its tokens only over the ones it
 * started from: a sign-in or a turn off saved meanwhile is newer and stays. Rotated tokens whose write failed are kept
 * and written by the next get before anything else, since the saved refresh token is spent.
 */
export function createCloudflareCredentials(opts: {
  store: RemoteStore;
  clientId: string | null;
  fetch?: typeof fetch;
  now: () => number;
}): CloudflareCredentialSource {
  let refreshing: Promise<CloudflareCredentials | null> | null = null;
  let unwritten: { into: SavedRelay; oauth: CloudflareTokens } | null = null;
  let rewriting: Promise<void> | null = null;

  const saved = (): SavedRelay | null => {
    const revision = opts.store.getCloudflareRevision();
    const config = opts.store.getCloudflareConfig();
    const secrets = opts.store.getCloudflareSecrets();
    return config === null || secrets === null ? null : { config, secrets, revision };
  };

  const read = (): CloudflareCredentials | { from: SavedRelay; refreshToken: string; clientId: string } | null => {
    const from = saved();
    if (from === null) return null;
    const { secrets } = from;
    if (secrets.apiToken !== null) return { auth: 'token', apiToken: secrets.apiToken };
    if (secrets.oauth === null) return null;
    if (secrets.oauth.expiresAt - TOKEN_REFRESH_MARGIN_MS > opts.now()) return { auth: 'oauth', oauth: secrets.oauth };
    if (secrets.oauth.refreshToken === null || opts.clientId === null) return null;
    return { from, refreshToken: secrets.oauth.refreshToken, clientId: opts.clientId };
  };

  const write = async (into: SavedRelay, oauth: CloudflareTokens): Promise<void> => {
    try {
      await opts.store.setCloudflare(into.config, { ...into.secrets, oauth });
      unwritten = null;
    } catch (err) {
      unwritten = err instanceof CloudflareWriteError && err.secretsWritten ? null : { into, oauth };
      throw err;
    }
  };

  const refresh = async (
    from: SavedRelay,
    clientId: string,
    refreshToken: string,
  ): Promise<CloudflareCredentials | null> => {
    let tokens: CloudflareTokens;
    try {
      tokens = await refreshCloudflareToken({
        clientId,
        refreshToken,
        ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}),
        now: opts.now,
      });
    } catch (err) {
      if (err instanceof CloudflareOAuthError && err.kind === 'invalid-grant') return null;
      throw err;
    }
    let into = from;
    // Unchanged since the refresh began, the entry is not read again: the keychain can refuse that read.
    if (opts.store.getCloudflareRevision() !== from.revision) {
      const latest = saved();
      if (latest === null || latest.secrets.oauth?.refreshToken !== refreshToken) {
        const current = read();
        return current === null || !('auth' in current) ? null : current;
      }
      into = latest;
    }
    await write(into, tokens);
    return { auth: 'oauth', oauth: tokens };
  };

  const saveRotation = async (): Promise<void> => {
    const pending = unwritten;
    if (pending === null) return;
    if (pending.into.revision !== opts.store.getCloudflareRevision()) {
      unwritten = null;
      return;
    }
    rewriting ??= write(pending.into, pending.oauth).finally(() => {
      rewriting = null;
    });
    await rewriting;
  };

  return {
    saveRotation,

    async get(): Promise<CloudflareCredentials | null> {
      await saveRotation();
      const current = read();
      if (current === null || 'auth' in current) return current;
      if (refreshing === null) {
        refreshing = refresh(current.from, current.clientId, current.refreshToken).finally(() => {
          refreshing = null;
        });
      }
      return await refreshing;
    },

    savedOAuth(secrets: CloudflareSecrets | null): CloudflareTokens | null {
      const pending = unwritten;
      if (pending !== null && pending.into.revision === opts.store.getCloudflareRevision()) return pending.oauth;
      return secrets?.oauth ?? null;
    },
  };
}

export interface CloudflareRelayOptions {
  store: RemoteStore;
  hostId: () => string;
  sharingOn: () => boolean;
  /** Streams from the relay; the gateway serves them like TCP connections. */
  acceptConnection: (stream: Duplex, meta: RelayConnectionMeta) => void;
  openExternal: (url: string) => Promise<void>;
  /** Brings Portato to the front once the browser sign-in answers. */
  focusApp?: () => void;
  /** Portato's public OAuth client; null in a build without one. */
  clientId: string | null;
  onChange: () => void;
  /** This device, named in the error when the relay refuses its key. */
  deviceKind: DeviceKind;
  fetch?: typeof fetch;
  apiBaseUrl?: string;
  now?: () => number;
  env?: NodeJS.ProcessEnv;
  connectSocket?: RelaySocketConnector;
  loopbackPort?: number;
  startLoopback?: typeof startCloudflareLoopback;
}

export interface CloudflareRelay {
  getState(): CloudflareState;
  /** What paired devices are told in pair and ping replies; null without a relay. */
  getRelay(): RelayEndpoint | null;
  /** The Cloudflare address to share, with the access key; null without a relay. */
  getAddress(): string | null;
  setUp(): Promise<void>;
  setUpWithToken(token: string): Promise<void>;
  signIn(): Promise<void>;
  /** Goes on with a first setup paused on a sign-in that reaches several accounts, into this one. */
  pickAccount(accountId: string): Promise<void>;
  retry(): Promise<void>;
  cancel(): void;
  turnOff(): Promise<void>;
  /** Starts or stops the host connector for the current sharing mode; redeploys a relay of an older version. */
  sync(): void;
  /**
   * Quit has begun: from now on turn off sends no delete, a first setup that stops leaves its Worker as at quit, and the
   * browser sign-in takes no answer.
   */
  beginQuit(): void;
  /**
   * Resolves once the revokes and token calls in flight are answered, at most {@link DISPOSE_DRAIN_MS} later, or
   * {@link ROTATION_DRAIN_MS} for a refresh of the saved sign-in and its write, and for a turn off whose delete was sent
   * with the revokes it ends with.
   */
  dispose(): Promise<void>;
}

export function createCloudflareRelay(opts: CloudflareRelayOptions): CloudflareRelay {
  const now = opts.now ?? Date.now;
  const env = opts.env ?? process.env;

  let phase: Phase = 'idle';
  let lastError: string | null = null;
  let needsSignIn = false;
  /** Why a sign-in is needed, when it is not just an expired one. */
  let signInText: string | null = null;
  /** The sign-in is needed by a Turn off: the next one only finishes it, also while sharing is off. */
  let offWaits = false;
  /**
   * The deploy attempt of the browser sign-in in flight for that Turn off, from before its listener binds until it
   * ends: sharing off does not stop it, and no redeploy runs meanwhile, since its new attempt would void the sign-in.
   */
  let offSignInGen: number | null = null;
  let connector: RelayHostConnector | null = null;
  let connectorKey = '';
  let connectorStatus: RelayHostStatus = 'stopped';
  /** Deployed by this run and not reached yet: the end of the warming window. */
  let freshUntil: number | null = null;
  let freshTimer: ReturnType<typeof setTimeout> | null = null;
  let limitResetsAt: number | null = null;
  let generation = 0;
  let loopback: CloudflareLoopback | null = null;
  let browserTimer: ReturnType<typeof setTimeout> | null = null;
  let busy = false;
  let redeployTried = '';
  /**
   * A redeploy sync turned away while the lock is held or the browser waits for a Turn-off sign-in: nothing else syncs
   * once it is over.
   */
  let redeployHeld = false;
  /**
   * The Worker a Turn off deleted in this run, or may have (a delete not answered with an HTTP error status): no
   * redeploy uploads it again, even while a failed forget keeps it saved, since it would let paired devices back in
   * with the same keys. Only a deploy the user starts clears it.
   */
  let turnedOff: string | null = null;
  let disposed = false;
  /** A new sign-in, held from the start of its deploy; saved, and the one it replaces ended, only by a deploy that ends. */
  let staged: CloudflareCredentials | null = null;
  /** A first setup waiting for the user to pick one of these accounts, with `staged`, in deploy attempt `gen`. */
  let picking: { accounts: CloudflareAccount[]; gen: number } | null = null;
  /** The secrets a save in flight writes: their sign-in is not ended as unsaved meanwhile. */
  let saving: CloudflareSecrets | null = null;
  let endingOrphan = false;
  /** Revokes, code exchanges, held refreshes and saves in flight: quit waits for them. */
  const inFlight = new Set<Promise<unknown>>();
  /** Saved sign-in refreshes with their writes, turn offs whose delete was sent and their revokes: quit waits longer. */
  const rotations = new Set<Promise<unknown>>();
  let drained: Promise<void> | null = null;
  let quitBegun: () => void = () => {};
  /** Rejects once quit begins: a wait that must not hold the quit drain races it. */
  const quitting = new Promise<never>((_, reject) => {
    quitBegun = () => reject(new Cancelled('cancelled'));
  });
  void quitting.catch(() => {});

  const track = <T>(work: Promise<T>, into: Set<Promise<unknown>> = inFlight): Promise<T> => {
    into.add(work);
    const settled = (): void => {
      into.delete(work);
    };
    void work.then(settled, settled);
    return work;
  };

  /** Waits for the work in flight {@link DISPOSE_DRAIN_MS} from now, and for rotations {@link ROTATION_DRAIN_MS}. */
  const drain = async (): Promise<void> => {
    const timers: Array<ReturnType<typeof setTimeout>> = [];
    const limit = (ms: number): Promise<'limit'> =>
      new Promise((resolve) => {
        timers.push(setTimeout(() => resolve('limit'), ms));
      });
    const waitFor = async (pending: () => Array<Promise<unknown>>, until: Promise<'limit'>): Promise<void> => {
      for (let work = pending(); work.length > 0; work = pending()) {
        if ((await Promise.race([Promise.allSettled(work), until])) === 'limit') return;
      }
    };
    const short = limit(DISPOSE_DRAIN_MS);
    const long = limit(ROTATION_DRAIN_MS);
    try {
      await waitFor(() => [...inFlight, ...rotations], short);
      await waitFor(() => [...rotations], long);
    } finally {
      for (const timer of timers) clearTimeout(timer);
    }
  };

  const changed = (): void => {
    if (!disposed) opts.onChange();
  };

  const isFresh = (): boolean => freshUntil !== null && now() < freshUntil;

  const clearFresh = (): void => {
    freshUntil = null;
    if (freshTimer !== null) clearTimeout(freshTimer);
    freshTimer = null;
  };

  const markFresh = (): void => {
    clearFresh();
    freshUntil = now() + WARMING_LIMIT_MS;
    freshTimer = setTimeout(() => {
      freshTimer = null;
      changed();
    }, WARMING_LIMIT_MS);
  };

  const credentials = createCloudflareCredentials({
    store: opts.store,
    clientId: opts.clientId,
    ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}),
    now,
  });

  const apiFor = (token: string): CloudflareApi => ({
    token,
    ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}),
    ...(opts.apiBaseUrl !== undefined ? { baseUrl: opts.apiBaseUrl } : {}),
  });

  const relayOf = (): RelayEndpoint | null => {
    const config = opts.store.getCloudflareConfig();
    const secrets = opts.store.getCloudflareSecrets();
    return config === null || secrets === null ? null : { url: config.url, accessKey: secrets.accessKey };
  };

  const stopConnector = (): void => {
    connector?.stop();
    connector = null;
    connectorKey = '';
    connectorStatus = 'stopped';
  };

  const startConnector = (config: CloudflareRelayConfig, secrets: CloudflareSecrets): void => {
    const key = `${config.url}#${secrets.hostKey}`;
    if (connector !== null && connectorKey === key) return;
    stopConnector();
    connectorKey = key;
    const next = createRelayHostConnector({
      url: config.url,
      hostKey: secrets.hostKey,
      allowInsecure: allowInsecureRelay(env),
      acceptConnection: opts.acceptConnection,
      ...(opts.connectSocket !== undefined ? { connectSocket: opts.connectSocket } : {}),
      onStatus: (status) => {
        if (connector !== next) return;
        connectorStatus = status;
        if (status === 'connected') {
          clearFresh();
          limitResetsAt = null;
          if (phase === 'connecting') phase = 'idle';
        } else if (status === 'limit') {
          limitResetsAt = nextUtcMidnight(now());
        }
        changed();
      },
    });
    connector = next;
    next.start();
  };

  const clearBrowser = (): void => {
    if (browserTimer !== null) clearTimeout(browserTimer);
    browserTimer = null;
    loopback?.close();
    loopback = null;
    offSignInGen = null;
  };

  const offSignInOpen = (): boolean => offSignInGen === generation;

  const tokenOf = (creds: CloudflareCredentials): string =>
    creds.auth === 'oauth' ? creds.oauth.accessToken : creds.apiToken;

  const secretsFor = (
    keys: { hostKey: string; accessKey: string },
    creds: CloudflareCredentials,
  ): CloudflareSecrets => ({
    hostKey: keys.hostKey,
    accessKey: keys.accessKey,
    oauth: creds.auth === 'oauth' ? creds.oauth : null,
    apiToken: creds.auth === 'token' ? creds.apiToken : null,
  });

  /** Both grants are the same sign-in, or both are none. */
  const sameGrant = (a: CloudflareTokens | null, b: CloudflareTokens | null): boolean =>
    a === null || b === null ? a === b : cloudflareRevokeTarget(a).token === cloudflareRevokeTarget(b).token;

  /**
   * Ends a sign-in nothing will keep: a grant left behind keeps Workers access with nothing to end it. True only once
   * Cloudflare has answered that it revoked it: a sign-in on disk is forgotten only then.
   */
  const endSignIn = async (grant: CloudflareTokens): Promise<boolean> => {
    if (opts.clientId === null) return false;
    const revoke = { clientId: opts.clientId, grant, ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}) };
    let outcome = await track(revokeCloudflareToken(revoke));
    for (const wait of REVOKE_WAITS_MS) {
      if (outcome !== 'try-again') break;
      await new Promise<void>((resolve) => {
        setTimeout(resolve, wait);
      });
      if (disposed) return false;
      outcome = await track(revokeCloudflareToken(revoke));
    }
    return outcome === 'revoked';
  };

  /** Starts the end of a sign-in; quit waits for its tries in `into` as well, when given. */
  const endLater = (grant: CloudflareTokens, into?: Set<Promise<unknown>>): void => {
    const ending = endSignIn(grant);
    if (into !== undefined) void track(ending, into);
    void ending.catch(() => {});
  };

  /** Ends, without waiting, an OAuth sign-in held in memory; never the saved one. */
  const endUnsaved = (creds: CloudflareCredentials | null, into?: Set<Promise<unknown>>): void => {
    if (creds === null || creds.auth !== 'oauth') return;
    const access = creds.oauth.accessToken;
    if (opts.store.getCloudflareSecrets()?.oauth?.accessToken === access || saving?.oauth?.accessToken === access) {
      return;
    }
    endLater(creds.oauth, into);
  };

  /**
   * Saves the relay with this credential, which the save owns until its write settles. Then the sign-in the store no
   * longer holds is ended: the replaced one, or after a failed write the new one, unless it is still held for Try again.
   * Which one is decided by what the store wrote, never by reading the secrets back: the keychain can refuse that read.
   */
  const keep = (
    config: CloudflareRelayConfig,
    secrets: CloudflareSecrets,
    replaced: CloudflareSecrets | null,
  ): Promise<void> =>
    track(
      (async () => {
        saving = secrets;
        let written = false;
        try {
          await opts.store.setCloudflare(config, secrets);
          written = true;
        } catch (err) {
          written = err instanceof CloudflareWriteError && err.secretsWritten;
          throw err;
        } finally {
          saving = null;
          const old = replaced?.oauth ?? null;
          const added = secrets.oauth;
          if (written) {
            if (old !== null && !sameGrant(old, added)) void endSignIn(old).catch(() => {});
          } else if (added !== null && replaced?.oauth?.accessToken !== added.accessToken) {
            const held = staged?.auth === 'oauth' ? staged.oauth.accessToken : null;
            if (held !== added.accessToken) void endSignIn(added).catch(() => {});
          }
        }
      })(),
    );

  /** Forgets the held sign-in and the account pick waiting on it. */
  const dropHeld = (): void => {
    const held = staged;
    staged = null;
    picking = null;
    if (phase === 'picking') phase = 'idle';
    endUnsaved(held);
  };

  /** An unsaved sign-in, refreshed first when its access token is near its end. */
  const refreshedIfOld = async (creds: CloudflareCredentials): Promise<CloudflareCredentials> => {
    if (creds.auth !== 'oauth' || creds.oauth.expiresAt - TOKEN_REFRESH_MARGIN_MS > now()) return creds;
    if (creds.oauth.refreshToken === null || opts.clientId === null) return creds;
    const oauth = await track(
      refreshCloudflareToken({
        clientId: opts.clientId,
        refreshToken: creds.oauth.refreshToken,
        ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}),
        now,
      }),
    );
    return { auth: 'oauth', oauth };
  };

  /** The held sign-in, refreshed first when its access token is near its end. */
  const freshHeld = async (): Promise<CloudflareCredentials | null> => {
    const held = staged;
    if (held === null) return null;
    const next = await refreshedIfOld(held);
    if (next === held) return held;
    if (staged !== held) {
      endUnsaved(next);
      throw new Cancelled('cancelled');
    }
    staged = next;
    return next;
  };

  /** The saved sign-in; quit waits for a refresh of it until its new tokens are on disk. */
  const savedCredentials = (): Promise<CloudflareCredentials | null> => track(credentials.get(), rotations);

  const deployOnce = async (creds: CloudflareCredentials, gen: number, account: CloudflareAccount): Promise<void> => {
    const check = (): void => {
      if (gen !== generation || disposed || !opts.sharingOn()) throw new Cancelled('cancelled');
    };
    const api = apiFor(tokenOf(creds));
    const previous = opts.store.getCloudflareConfig();
    const previousSecrets = opts.store.getCloudflareSecrets();
    // New keys would lock out every paired device away from home, and the sign-in on disk could not be ended.
    if (previous !== null && previousSecrets === null) throw new Error(KEYS_UNREADABLE_TEXT);

    let subdomain = await getWorkersSubdomain(api, account.id);
    check();
    const hostId = opts.hostId();
    if (subdomain === null) {
      for (let attempt = 0; subdomain === null; attempt += 1) {
        const name =
          attempt === 0 ? `portato-${hostId.slice(0, 8).toLowerCase()}` : `portato-${randomBytes(5).toString('hex')}`;
        try {
          subdomain = await createWorkersSubdomain(api, account.id, name);
        } catch (err) {
          if (!(err instanceof CloudflareApiError && err.kind === 'conflict') || attempt + 1 >= SUBDOMAIN_TRIES)
            throw err;
        }
        check();
      }
    }

    // Paired devices dial the saved Worker, also after the host id changes: a new name would leave it unrecorded.
    const scriptName = previous?.scriptName ?? relayScriptName(hostId);
    const keys = previousSecrets ?? { hostKey: newRelayKey(), accessKey: newRelayKey() };
    const sameScript = previous !== null && previous.accountId === account.id;
    const deleteOnce = (): Promise<'removed' | 'try-again' | 'refused'> =>
      deleteRelayScript(api, account.id, scriptName).then(
        () => 'removed' as const,
        (err: unknown) =>
          err instanceof CloudflareApiError && (err.kind === 'network' || err.status === 429 || err.status >= 500)
            ? 'try-again'
            : 'refused',
      );
    /**
     * A first deploy that stops after the upload would leave a Worker in the account that nothing records. True once
     * Cloudflare has deleted it or no longer has it.
     */
    const removeWorker = async (): Promise<boolean> => {
      let outcome = await deleteOnce();
      for (const wait of REVOKE_WAITS_MS) {
        if (outcome !== 'try-again') break;
        await new Promise<void>((resolve) => {
          setTimeout(resolve, wait);
        });
        if (disposed) return false;
        outcome = await deleteOnce();
      }
      return outcome === 'removed';
    };
    /** Shown even when Cancel or sharing off stopped this attempt: nothing else records the Worker. */
    const workerLeft = (): Error => {
      lastError = workerLeftText(account, scriptName);
      changed();
      return new Error(lastError);
    };
    // A stopped first setup deletes only a Worker it saw created, and names any other its upload may have reached.
    let createdHere = false;
    let withMigration = true;
    if (!sameScript) {
      createdHere = !(await relayScriptExists(api, account.id, scriptName).catch(() => true));
      check();
    } else if (previous.deployedVersion !== null) {
      // A Worker deleted outside Portato comes back only with the migration that creates its Durable Object class.
      withMigration = !(await relayScriptExists(api, account.id, scriptName));
      check();
    }
    const upload = {
      accountId: account.id,
      scriptName,
      source: RELAY_SOURCE,
      compatibilityDate: RELAY_COMPATIBILITY_DATE,
      hostKeySha256: sha256Hex(keys.hostKey),
      accessKeySha256: sha256Hex(keys.accessKey),
      withMigration,
    };
    turnedOff = null;
    try {
      try {
        await uploadRelayScript(api, upload);
      } catch (err) {
        // The script is already there (an earlier install, or a deploy that stopped half way): its tag is applied.
        if (
          !(
            err instanceof CloudflareApiError &&
            err.codes.includes(CODE_MIGRATION_TAG_MISMATCH) &&
            upload.withMigration
          )
        ) {
          throw err;
        }
        createdHere = false;
        check();
        await uploadRelayScript(api, { ...upload, withMigration: false });
      }
    } catch (err) {
      // Without an answer, or with a 5xx or an unreadable success, Cloudflare may have stored the upload.
      const notStored =
        err instanceof Cancelled ||
        (err instanceof CloudflareApiError &&
          ((err.status >= 400 && err.status < 500) || (err.status === 0 && err.kind !== 'network')));
      if (!sameScript && !disposed && !notStored && !(createdHere && (await removeWorker()))) throw workerLeft();
      throw err;
    }
    try {
      check();
      await enableScriptSubdomain(api, account.id, scriptName);
      check();
    } catch (err) {
      if (!sameScript && !disposed && !(createdHere && (await removeWorker()))) throw workerLeft();
      throw err;
    }

    const config: CloudflareRelayConfig = {
      accountId: account.id,
      accountName: storedAccountName(account),
      scriptName,
      subdomain,
      url: `https://${scriptName}.${subdomain}.workers.dev`,
      deployedVersion: RELAY_VERSION,
      auth: creds.auth,
    };
    try {
      // A refresh whose write failed is the live grant, not the spent token still on disk.
      const replaced =
        previousSecrets === null ? null : { ...previousSecrets, oauth: credentials.savedOAuth(previousSecrets) };
      await keep(config, secretsFor(keys, creds), replaced);
    } catch (err) {
      let failure = err;
      if (!sameScript && !disposed) {
        const removed = createdHere && (await removeWorker());
        // Forgotten only once Cloudflare has ended it: a sign-in left on disk is ended at the next sync or launch.
        if (staged === creds && opts.store.getCloudflareConfig() === null) {
          staged = null;
          const ended = creds.auth === 'oauth' ? await endSignIn(creds.oauth) : true;
          if (ended && err instanceof CloudflareWriteError && err.secretsWritten) {
            await opts.store.setCloudflare(null, null).catch(() => {});
          }
        }
        if (!removed) failure = workerLeft();
      }
      // Its secrets are on disk beside the saved relay: quit must not end it, and a refresh must be saved.
      if (staged === creds && err instanceof CloudflareWriteError && err.secretsWritten) staged = null;
      throw failure;
    }
    staged = null;
    // A save that started finishes: after a Cancel during it, the saved relay must still connect.
    if (disposed) throw new Cancelled('cancelled');
    needsSignIn = false;
    signInText = null;
    offWaits = false;
    markFresh();
    phase = 'connecting';
    stopConnector();
    changed();
    sync();
  };

  /**
   * A sign-in that reached the relay's account is not what failed, so a later failure shows its own error. Cancel or
   * sharing off changes nothing: the saved sign-in is still the one Cloudflare refused.
   */
  const deployInto = async (creds: CloudflareCredentials, gen: number, account: CloudflareAccount): Promise<void> => {
    try {
      await deployOnce(creds, gen, account);
    } catch (err) {
      if (gen === generation && !(err instanceof Cancelled)) {
        needsSignIn = false;
        signInText = null;
        offWaits = false;
      }
      throw err;
    }
  };

  const deploy = async (creds: CloudflareCredentials, gen: number, signedIn: boolean): Promise<void> => {
    const check = (): void => {
      if (gen !== generation || disposed || !opts.sharingOn()) throw new Cancelled('cancelled');
    };
    if (signedIn) staged = creds;
    if (!opts.store.hasOsKeychain()) throw new Error(KEYCHAIN_TEXT);
    phase = 'deploying';
    lastError = null;
    changed();

    const api = apiFor(tokenOf(creds));
    const previous = opts.store.getCloudflareConfig();
    if (previous !== null) {
      // Deploying anywhere else would leave the relay paired devices know running in an account nothing records.
      let account: CloudflareAccount | null;
      try {
        account = await findCloudflareAccount(api, previous.accountId);
        check();
      } catch (err) {
        // Turn off and Try again may use a new sign-in only once it reached the relay's account.
        if (signedIn && !disposed) dropHeld();
        throw err;
      }
      if (account === null) throw new OtherAccount(relayAccountText(previous));
      await deployInto(creds, gen, account);
      return;
    }
    const accounts = await listCloudflareAccounts(api);
    check();
    const [first] = accounts;
    if (first === undefined) throw new Error(NO_ACCOUNT_TEXT);
    if (accounts.length === 1) {
      await deployInto(creds, gen, first);
      return;
    }
    picking = { accounts, gen };
    phase = 'picking';
    changed();
  };

  const resumeRedeploy = (): void => {
    if (!redeployHeld || offSignInOpen()) return;
    redeployHeld = false;
    if (opts.sharingOn()) sync();
  };

  /** Setup, retry, the redeploy and turn off run one at a time; a second one is turned away. */
  const exclusive = async <T>(task: () => Promise<T>): Promise<T> => {
    if (busy) throw new Error(BUSY_TEXT);
    busy = true;
    try {
      return await task();
    } finally {
      busy = false;
      resumeRedeploy();
    }
  };

  /** Runs one setup step under the lock, in a new deploy attempt or the paused one `resume`; errors land in the state. */
  const run = (task: (gen: number) => Promise<void>, resume?: number): Promise<void> =>
    exclusive(async () => {
      const gen = resume ?? ++generation;
      try {
        await task(gen);
      } catch (err) {
        // Without a saved relay, neither Try again nor turn off can use a held sign-in.
        if (!disposed && opts.store.getCloudflareConfig() === null) dropHeld();
        if (gen === generation && !disposed) {
          phase = 'idle';
          if (!(err instanceof Cancelled)) {
            lastError = errorText(err);
            if (
              err instanceof OtherAccount ||
              (err instanceof CloudflareApiError && err.kind === 'auth') ||
              (err instanceof CloudflareOAuthError && err.kind === 'invalid-grant')
            ) {
              needsSignIn = opts.store.getCloudflareConfig() !== null;
              signInText = err instanceof OtherAccount ? err.message : null;
              offWaits = false;
              dropHeld();
            }
          }
          changed();
        }
        if (!(err instanceof Cancelled)) throw err;
      }
    });

  /** A Turn off waits for a new sign-in to delete the saved relay with. */
  const offNeedsSignIn = (): boolean => needsSignIn && offWaits && opts.store.getCloudflareConfig() !== null;

  /** Sign in in the browser; resolves once the browser is open (the rest runs when Cloudflare calls back). */
  const browserSignIn = async (): Promise<void> => {
    if (opts.clientId === null) throw new Error(NO_OAUTH_TEXT);
    const forOff = offNeedsSignIn();
    if (!forOff && !opts.sharingOn()) throw new Error(SHARING_OFF_TEXT);
    if (!opts.store.hasOsKeychain()) throw new Error(KEYCHAIN_TEXT);
    if (busy) throw new Error(BUSY_TEXT);
    const clientId = opts.clientId;
    clearBrowser();
    dropHeld();
    const gen = ++generation;
    offSignInGen = forOff ? gen : null;
    const pkce = newCloudflarePkce();
    let redirectUri = CLOUDFLARE_REDIRECT_URI;
    const bound = (opts.startLoopback ?? startCloudflareLoopback)(
      pkce.state,
      async (cb) => {
        // Once quit begins, an exchange could answer after the drain with a grant nothing ends.
        if (gen !== generation || disposed) return 'failed';
        // The listener stays open until this answer's page is sent, so Cancel during the exchange can still free the port.
        if (browserTimer !== null) clearTimeout(browserTimer);
        browserTimer = null;
        opts.focusApp?.();
        if (cb.kind === 'error') {
          phase = 'idle';
          offSignInGen = null;
          lastError =
            cb.error === 'access_denied' ? SIGN_IN_CANCELLED_TEXT : `Cloudflare sign-in failed (${cb.error}).`;
          changed();
          resumeRedeploy();
          return 'failed';
        }
        let tokens: CloudflareTokens;
        try {
          tokens = await track(
            exchangeCloudflareCode({
              clientId,
              code: cb.code,
              verifier: pkce.verifier,
              redirectUri,
              ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}),
              now,
            }),
          );
        } catch (err) {
          if (gen !== generation) return 'failed';
          phase = 'idle';
          offSignInGen = null;
          lastError = errorText(err);
          changed();
          resumeRedeploy();
          return 'failed';
        }
        if (gen !== generation) {
          endUnsaved({ auth: 'oauth', oauth: tokens });
          return 'failed';
        }
        if (busy) {
          endUnsaved({ auth: 'oauth', oauth: tokens });
          phase = 'idle';
          offSignInGen = null;
          lastError = BUSY_TEXT;
          changed();
          resumeRedeploy();
          return 'failed';
        }
        const signedIn: CloudflareCredentials = { auth: 'oauth', oauth: tokens };
        if (forOff) void turnOffWith(signedIn).catch(() => {});
        else void run((deployGen) => deploy(signedIn, deployGen, true)).catch(() => {});
        return 'connected';
      },
      opts.loopbackPort !== undefined ? { port: opts.loopbackPort } : undefined,
    );
    let server: CloudflareLoopback;
    try {
      server = await bound;
    } catch (err) {
      if (offSignInGen === gen) {
        offSignInGen = null;
        resumeRedeploy();
      }
      throw err;
    }
    // A Turn off, Cancel or newer sign-in that ran during the bind owns the row now.
    if (gen !== generation || disposed) {
      server.close();
      return;
    }
    loopback = server;
    redirectUri = cloudflareRedirectUri(server.port);
    phase = 'browser';
    lastError = null;
    const timer = setTimeout(() => {
      release();
      if (gen !== generation || phase !== 'browser') return;
      generation += 1;
      phase = 'idle';
      lastError = SIGN_IN_TIMED_OUT_TEXT;
      changed();
      resumeRedeploy();
    }, BROWSER_WAIT_MS);
    timer.unref?.();
    browserTimer = timer;
    /** Closes this attempt's listener and wait, never a newer attempt's. */
    const release = (): void => {
      clearTimeout(timer);
      if (browserTimer === timer) browserTimer = null;
      server.close();
      if (loopback === server) loopback = null;
    };
    changed();
    try {
      await opts.openExternal(cloudflareAuthUrl({ clientId, pkce, redirectUri }));
    } catch (err) {
      release();
      if (gen === generation) {
        generation += 1;
        phase = 'idle';
        changed();
        resumeRedeploy();
      }
      throw err;
    }
  };

  const redeployIfOld = (config: CloudflareRelayConfig): void => {
    if (
      config.deployedVersion === RELAY_VERSION ||
      redeployTried === RELAY_VERSION ||
      config.scriptName === turnedOff
    ) {
      return;
    }
    if (busy || offSignInOpen()) {
      redeployHeld = true;
      return;
    }
    redeployTried = RELAY_VERSION;
    let cancelled = false;
    void run(async (gen) => {
      try {
        const creds = (await freshHeld()) ?? (await savedCredentials());
        if (creds === null) {
          needsSignIn = true;
          changed();
          return;
        }
        await deploy(creds, gen, false);
      } catch (err) {
        if (err instanceof Cancelled) {
          redeployTried = '';
          cancelled = true;
        }
        throw err;
      }
    })
      .catch(() => {})
      .then(() => {
        // Sharing can be back on before this run frees the lock, and its sync was turned away while it held it.
        if (cancelled && !disposed && opts.sharingOn()) sync();
      });
  };

  /** Ends a setup that has not finished: the browser wait, the account pick, or a deploy at its next check. */
  const stopSetup = (): void => {
    if (phase === 'idle') return;
    if (phase === 'picking') dropHeld();
    clearBrowser();
    generation += 1;
    phase = 'idle';
    changed();
    resumeRedeploy();
  };

  /**
   * Saved secrets with no relay saved beside them, left by a forget whose secrets write failed or by a turn off that
   * could not read them, and the OAuth sign-in in them to end first; null for an API token.
   */
  const leftBehind = (): { grant: CloudflareTokens | null } | null => {
    if (opts.store.getCloudflareConfig() !== null) return null;
    const secrets = opts.store.getCloudflareSecrets();
    return secrets === null ? null : { grant: secrets.oauth };
  };

  /** A saved OAuth sign-in with no relay saved beside it. */
  const orphanGrant = (): CloudflareTokens | null => leftBehind()?.grant ?? null;

  /**
   * Ends an orphaned sign-in, then forgets it once Cloudflare has ended it. Never starts beside a save or forget, which
   * writes one file before the other; only the forget takes the lock, so setup and a browser answer can run meanwhile.
   */
  const endOrphan = (): void => {
    if (disposed || busy || endingOrphan) return;
    const left = leftBehind();
    if (left === null) return;
    const { grant } = left;
    endingOrphan = true;
    void track(
      (async () => {
        try {
          if (grant !== null && !(await endSignIn(grant))) return;
          await exclusive(async () => {
            const still = leftBehind();
            if (still !== null && sameGrant(still.grant, grant)) await opts.store.setCloudflare(null, null);
          });
        } finally {
          endingOrphan = false;
        }
      })(),
    ).catch(() => {});
  };

  function sync(): void {
    if (disposed) return;
    endOrphan();
    if (!opts.sharingOn() && phase !== 'connecting' && !offSignInOpen()) stopSetup();
    const config = opts.store.getCloudflareConfig();
    const secrets = opts.store.getCloudflareSecrets();
    if (config === null || secrets === null || !opts.sharingOn()) {
      if (connector !== null) {
        stopConnector();
        changed();
      }
      return;
    }
    startConnector(config, secrets);
    redeployIfOld(config);
  }

  /** The relay refuses this Mac's key, and not in the minutes after a deploy while the new secrets spread. */
  const refused = (): boolean => connectorStatus === 'unauthorized' && !isFresh();

  /** A relay is saved but its keys and sign-in cannot be read: it still shows, so Turn off can end it. */
  const keysUnreadable = (): boolean =>
    opts.store.getCloudflareConfig() !== null && opts.store.getCloudflareSecrets() === null;

  const status = (): CloudflareStatus => {
    if (phase === 'browser') return 'browser';
    if (phase === 'deploying') return 'deploying';
    if (phase === 'picking') return 'pick-account';
    if (!opts.sharingOn()) return offNeedsSignIn() ? 'needs-sign-in' : 'sharing-off';
    if (opts.store.getCloudflareConfig() === null) return lastError !== null ? 'error' : 'not-set-up';
    if (needsSignIn) return 'needs-sign-in';
    if (lastError !== null || refused() || keysUnreadable()) return 'error';
    switch (connectorStatus) {
      case 'connected':
        return 'ready';
      case 'limit':
        return 'limit';
      case 'reconnecting':
      case 'unauthorized':
        // A new workers.dev name can take minutes to resolve, and the edge can serve the old secrets for a while.
        return isFresh() ? 'warming' : 'reconnecting';
      default:
        return 'connecting';
    }
  };

  /**
   * Turn off: deletes the relay, then forgets it and ends its sign-ins. `signedIn` is a new sign-in for a Turn off that
   * waits for one: it deletes only once it reaches the relay's account, and a Turn off it cannot finish still waits.
   */
  const turnOffWith = async (signedIn: CloudflareCredentials | null): Promise<void> => {
    const off: Promise<void> = exclusive(async () => {
      // The browser that sent this sign-in still waits for its answer page.
      if (signedIn === null) clearBrowser();
      picking = null;
      generation += 1;
      phase = 'idle';
      // Quit must not end the held sign-in while the refresh and the delete still use it: turn off ends it itself.
      let owned = signedIn ?? staged;
      if (signedIn !== null) endUnsaved(staged);
      staged = null;
      /** Once a delete is sent, quit waits as long for the revokes that close turn off as for the delete. */
      let closing: Set<Promise<unknown>> | undefined;
      try {
        const config = opts.store.getCloudflareConfig();
        /** The saved sign-in to end, read before the delete: the keychain can refuse a read after it. */
        let ended: CloudflareTokens | null = null;
        /** The saved secrets could not be read: they stay sealed on disk until the left-behind cleanup can end them. */
        let keepSecrets = false;
        let forget = true;
        if (config !== null) {
          // A forget that removes only the relay leaves the sign-in on disk for the left-behind cleanup to end: that must
          // be the live grant, not the refresh token a rotation whose write failed has spent.
          await track(credentials.saveRotation(), rotations);
          // Nothing is forgotten here until Cloudflare has deleted the relay, or answers that it is gone.
          const signInFirst = (): Error => {
            needsSignIn = true;
            offWaits = true;
            signInText = SIGN_IN_TO_TURN_OFF_TEXT;
            changed();
            return new Error(SIGN_IN_TO_TURN_OFF_TEXT);
          };
          /**
           * Once quit has begun no delete goes out: the relay stays recorded while it still exists. A delete sent before
           * has quit wait for its answer and the forget as long as for a rotation.
           */
          const remove = (creds: CloudflareCredentials): Promise<void> => {
            if (disposed) throw new Cancelled('cancelled');
            closing = rotations;
            void track(off, rotations);
            const block = (): void => {
              turnedOff = config.scriptName;
              redeployHeld = false;
            };
            return deleteRelayScript(apiFor(tokenOf(creds)), config.accountId, config.scriptName).then(
              block,
              (err: unknown) => {
                if (!(err instanceof CloudflareApiError && err.status >= 400 && err.status < 600)) block();
                throw err;
              },
            );
          };
          let held: CloudflareCredentials | null = null;
          if (owned !== null) {
            try {
              owned = await refreshedIfOld(owned);
              held = owned;
            } catch {
              held = null;
            }
          }
          // A new sign-in deletes only in the relay's account: elsewhere a missing script would forget a live Worker.
          // Quit drops the lookup, so the new grant's revoke starts within the quit drain.
          if (held !== null && signedIn !== null) {
            const lookup = findCloudflareAccount(apiFor(tokenOf(held)), config.accountId);
            const account = await Promise.race([lookup, quitting]);
            if (account === null) throw new OtherAccount(relayAccountText(config));
          }
          let deleted = false;
          if (held !== null) {
            const secrets = opts.store.getCloudflareSecrets();
            ended = credentials.savedOAuth(secrets);
            keepSecrets = secrets === null;
            const removing = remove(held);
            try {
              await removing;
              deleted = true;
            } catch (err) {
              if (!(err instanceof CloudflareApiError && err.kind === 'auth')) throw new Error(DELETE_FAILED_TEXT);
            }
          }
          if (!deleted) {
            // No delete can follow once quit has begun, and a refresh answered at exit would spend the saved sign-in.
            if (disposed) throw new Cancelled('cancelled');
            let saved: CloudflareCredentials | null;
            try {
              saved = await savedCredentials();
            } catch {
              throw new Error(DELETE_FAILED_TEXT);
            }
            if (saved === null) throw signInFirst();
            ended = saved.auth === 'oauth' ? saved.oauth : null;
            keepSecrets = false;
            const removing = remove(saved);
            try {
              await removing;
            } catch (err) {
              if (err instanceof CloudflareApiError && err.kind === 'auth') throw signInFirst();
              throw new Error(DELETE_FAILED_TEXT);
            }
          }
        } else {
          const orphan = orphanGrant();
          // Kept until Cloudflare has ended it: once forgotten, nothing could end it. One the keychain cannot read stays.
          forget = orphan !== null ? await endSignIn(orphan) : opts.store.getCloudflareSecrets() !== null;
        }
        stopConnector();
        /** The relay is forgotten but not its secrets: the left-behind cleanup ends the sign-in they hold. */
        let removedOnly: { err: unknown } | null = null;
        if (forget) {
          try {
            await (keepSecrets ? opts.store.forgetCloudflareRelay() : opts.store.setCloudflare(null, null));
          } catch (err) {
            if (config === null || opts.store.getCloudflareConfig() !== null) throw err;
            removedOnly = { err };
          } finally {
            // A sync during the write still saw the relay saved and dialed the deleted Worker.
            if (opts.store.getCloudflareConfig() === null) stopConnector();
          }
        }
        lastError = null;
        needsSignIn = false;
        signInText = null;
        offWaits = false;
        limitResetsAt = null;
        redeployTried = '';
        changed();
        if (removedOnly !== null) throw removedOnly.err;
        if (ended !== null) endLater(ended, closing);
      } catch (err) {
        if (
          signedIn !== null &&
          !disposed &&
          !(err instanceof Cancelled) &&
          opts.store.getCloudflareConfig() !== null
        ) {
          needsSignIn = true;
          offWaits = true;
          signInText = errorText(err);
          changed();
        }
        throw err;
      } finally {
        endUnsaved(owned, closing);
      }
    });
    // Quit waits for it: once the relay is deleted, the saved sign-in is still to be forgotten and ended.
    await track(off);
  };

  endOrphan();

  return {
    getState(): CloudflareState {
      const config = opts.store.getCloudflareConfig();
      const setUp = config !== null;
      const current = status();
      const progress =
        current === 'deploying'
          ? 0.5
          : current === 'connecting' && phase === 'connecting'
            ? 0.85
            : current === 'warming'
              ? 0.9
              : null;
      const error =
        lastError ??
        (keysUnreadable() ? KEYS_UNREADABLE_TEXT : refused() ? relayKeyRefusedText(opts.deviceKind) : null);
      return {
        status: current,
        setUp,
        progress,
        hostName: config === null ? null : relayHostName(config.url),
        accountName: config?.accountName ?? null,
        auth: config?.auth ?? null,
        oauthAvailable: opts.clientId !== null,
        limitResetsAt: current === 'limit' ? limitResetsAt : null,
        error: current === 'error' ? error : current === 'needs-sign-in' ? signInText : null,
        tokenTemplateUrl: cloudflareTokenTemplateUrl(),
        accounts:
          current === 'pick-account' && picking !== null
            ? picking.accounts.map((account) => ({ id: account.id, name: account.name }))
            : [],
      };
    },

    getRelay(): RelayEndpoint | null {
      return relayOf();
    },

    getAddress(): string | null {
      const relay = relayOf();
      return relay === null ? null : formatCloudflareAddress(relay);
    },

    setUp: browserSignIn,
    signIn: browserSignIn,

    async setUpWithToken(token: string): Promise<void> {
      const forOff = offNeedsSignIn();
      if (!forOff && !opts.sharingOn()) throw new Error(SHARING_OFF_TEXT);
      clearBrowser();
      const signedIn: CloudflareCredentials = { auth: 'token', apiToken: token.trim() };
      if (forOff) {
        await turnOffWith(signedIn);
        return;
      }
      await run((gen) => {
        dropHeld();
        return deploy(signedIn, gen, true);
      });
    },

    async pickAccount(accountId: string): Promise<void> {
      if (!opts.sharingOn()) throw new Error(SHARING_OFF_TEXT);
      const pick = picking;
      const creds = staged;
      if (phase !== 'picking' || pick === null || pick.gen !== generation || creds === null) {
        throw new Error(NOT_PICKING_TEXT);
      }
      const account = pick.accounts.find((entry) => entry.id === accountId);
      if (account === undefined) throw new Error(UNKNOWN_ACCOUNT_TEXT);
      await run(async (gen) => {
        picking = null;
        phase = 'deploying';
        lastError = null;
        changed();
        const held = await freshHeld();
        if (held === null || gen !== generation || disposed) throw new Cancelled('cancelled');
        await deployInto(held, gen, account);
      }, pick.gen);
    },

    async retry(): Promise<void> {
      lastError = null;
      const config = opts.store.getCloudflareConfig();
      if (config === null) {
        changed();
        return;
      }
      await run(async (gen) => {
        const creds = (await freshHeld()) ?? (await savedCredentials());
        if (creds === null) {
          needsSignIn = true;
          changed();
          return;
        }
        await deploy(creds, gen, false);
      });
    },

    cancel: stopSetup,

    turnOff: () => turnOffWith(null),

    sync,

    beginQuit(): void {
      disposed = true;
      quitBegun();
      clearBrowser();
    },

    dispose(): Promise<void> {
      if (drained === null) {
        disposed = true;
        quitBegun();
        dropHeld();
        generation += 1;
        clearFresh();
        clearBrowser();
        stopConnector();
        drained = drain();
      }
      return drained;
    },
  };
}
