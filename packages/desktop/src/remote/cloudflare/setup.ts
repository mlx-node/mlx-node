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
  uploadRelayScript,
  type CloudflareApi,
} from './api.js';
import {
  cloudflareAuthUrl,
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
export const SIGN_IN_TO_TURN_OFF_TEXT = 'Sign in to Cloudflare again, then turn off.';
function relayAccountText(config: CloudflareRelayConfig): string {
  return `Sign in to the Cloudflare account that holds this relay (${config.accountName || config.accountId}).`;
}
export const KEYCHAIN_TEXT = CLOUDFLARE_KEYCHAIN_TEXT;

export function relayScriptName(hostId: string): string {
  return `portato-relay-${hostId.slice(0, 8).toLowerCase()}`;
}

export function nextUtcMidnight(now: number): number {
  const d = new Date(now);
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate() + 1);
}

function sha256Hex(value: string): string {
  return createHash('sha256').update(value, 'utf8').digest('hex');
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

class Cancelled extends Error {}
class OtherAccount extends Error {}

type Phase = 'idle' | 'browser' | 'deploying' | 'connecting';

export type CloudflareCredentials = { auth: 'oauth'; oauth: CloudflareTokens } | { auth: 'token'; apiToken: string };

export interface CloudflareCredentialSource {
  /** Credentials that work now, refreshing an OAuth sign-in near its end; null when only a new sign-in helps. */
  get(): Promise<CloudflareCredentials | null>;
}

/**
 * The saved Cloudflare credentials. Cloudflare rotates the refresh token on every refresh and ends the sign-in when
 * one is used twice, so concurrent callers share one refresh, and a refresh saves its tokens only over the ones it
 * started from: a sign-in or a turn off saved meanwhile is newer and stays.
 */
export function createCloudflareCredentials(opts: {
  store: RemoteStore;
  clientId: string | null;
  fetch?: typeof fetch;
  now: () => number;
}): CloudflareCredentialSource {
  let refreshing: Promise<CloudflareCredentials | null> | null = null;

  const read = (): CloudflareCredentials | { refreshToken: string; clientId: string } | null => {
    const config = opts.store.getCloudflareConfig();
    const secrets = opts.store.getCloudflareSecrets();
    if (config === null || secrets === null) return null;
    if (config.auth === 'token') {
      return secrets.apiToken === null ? null : { auth: 'token', apiToken: secrets.apiToken };
    }
    if (secrets.oauth === null) return null;
    if (secrets.oauth.expiresAt - TOKEN_REFRESH_MARGIN_MS > opts.now()) return { auth: 'oauth', oauth: secrets.oauth };
    if (secrets.oauth.refreshToken === null || opts.clientId === null) return null;
    return { refreshToken: secrets.oauth.refreshToken, clientId: opts.clientId };
  };

  const refresh = async (clientId: string, refreshToken: string): Promise<CloudflareCredentials | null> => {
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
    const config = opts.store.getCloudflareConfig();
    const secrets = opts.store.getCloudflareSecrets();
    if (config === null || secrets === null || secrets.oauth?.refreshToken !== refreshToken) {
      const current = read();
      return current === null || !('auth' in current) ? null : current;
    }
    await opts.store.setCloudflare(config, { ...secrets, oauth: tokens });
    return { auth: 'oauth', oauth: tokens };
  };

  return {
    async get(): Promise<CloudflareCredentials | null> {
      const current = read();
      if (current === null || 'auth' in current) return current;
      if (refreshing === null) {
        refreshing = refresh(current.clientId, current.refreshToken).finally(() => {
          refreshing = null;
        });
      }
      return await refreshing;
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
  retry(): Promise<void>;
  cancel(): void;
  turnOff(): Promise<void>;
  /** Starts or stops the host connector for the current sharing mode; redeploys a relay of an older version. */
  sync(): void;
  dispose(): void;
}

export function createCloudflareRelay(opts: CloudflareRelayOptions): CloudflareRelay {
  const now = opts.now ?? Date.now;
  const env = opts.env ?? process.env;

  let phase: Phase = 'idle';
  let lastError: string | null = null;
  let needsSignIn = false;
  /** Why a sign-in is needed, when it is not just an expired one. */
  let signInText: string | null = null;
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
  let disposed = false;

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
  };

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

  /** Saves the relay with this credential, and ends the OAuth sign-in it replaces. */
  const keep = async (
    config: CloudflareRelayConfig,
    secrets: CloudflareSecrets,
    replaced: CloudflareSecrets | null,
  ): Promise<void> => {
    const old = replaced?.oauth?.refreshToken ?? null;
    if (old !== null && old !== secrets.oauth?.refreshToken && opts.clientId !== null) {
      void revokeCloudflareToken({
        clientId: opts.clientId,
        token: old,
        ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}),
      });
    }
    await opts.store.setCloudflare(config, secrets);
  };

  const deploy = async (creds: CloudflareCredentials, gen: number): Promise<void> => {
    const check = (): void => {
      if (gen !== generation || disposed) throw new Cancelled('cancelled');
    };
    if (!opts.store.hasOsKeychain()) throw new Error(KEYCHAIN_TEXT);
    phase = 'deploying';
    lastError = null;
    changed();

    const api = apiFor(tokenOf(creds));
    const previous = opts.store.getCloudflareConfig();
    const previousSecrets = opts.store.getCloudflareSecrets();
    // Deploying anywhere else would leave the relay paired devices know running in an account nothing records.
    const account =
      previous === null
        ? ((await listCloudflareAccounts(api))[0] ?? null)
        : await findCloudflareAccount(api, previous.accountId);
    check();
    if (account === null) {
      throw previous === null ? new Error(NO_ACCOUNT_TEXT) : new OtherAccount(relayAccountText(previous));
    }
    needsSignIn = false;
    signInText = null;
    // Kept now, so a step below that fails leaves a credential that works for Try again.
    let held = previousSecrets;
    if (previous !== null && previousSecrets !== null) {
      held = secretsFor(previousSecrets, creds);
      await keep({ ...previous, auth: creds.auth }, held, previousSecrets);
      check();
    }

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

    const scriptName = relayScriptName(hostId);
    const keys = previousSecrets ?? { hostKey: newRelayKey(), accessKey: newRelayKey() };
    const sameScript = previous !== null && previous.accountId === account.id && previous.scriptName === scriptName;
    const upload = {
      accountId: account.id,
      scriptName,
      source: RELAY_SOURCE,
      compatibilityDate: RELAY_COMPATIBILITY_DATE,
      hostKeySha256: sha256Hex(keys.hostKey),
      accessKeySha256: sha256Hex(keys.accessKey),
      withMigration: !(sameScript && previous.deployedVersion !== null),
    };
    try {
      await uploadRelayScript(api, upload);
    } catch (err) {
      // The script is already there (an earlier install, or a deploy that stopped half way): its tag is applied.
      if (
        !(err instanceof CloudflareApiError && err.codes.includes(CODE_MIGRATION_TAG_MISMATCH) && upload.withMigration)
      ) {
        throw err;
      }
      await uploadRelayScript(api, { ...upload, withMigration: false });
    }
    try {
      check();
      await enableScriptSubdomain(api, account.id, scriptName);
      check();
    } catch (err) {
      // A first deploy that stops here would leave a Worker in the account that nothing records.
      if (!sameScript && !disposed) await deleteRelayScript(api, account.id, scriptName).catch(() => {});
      throw err;
    }

    const config: CloudflareRelayConfig = {
      accountId: account.id,
      accountName: account.name,
      scriptName,
      subdomain,
      url: `https://${scriptName}.${subdomain}.workers.dev`,
      deployedVersion: RELAY_VERSION,
      auth: creds.auth,
    };
    await keep(config, secretsFor(keys, creds), held);
    check();
    needsSignIn = false;
    signInText = null;
    markFresh();
    phase = 'connecting';
    stopConnector();
    changed();
    sync();
  };

  /** Setup, retry, the redeploy and turn off run one at a time; a second one is turned away. */
  const exclusive = async <T>(task: () => Promise<T>): Promise<T> => {
    if (busy) throw new Error(BUSY_TEXT);
    busy = true;
    try {
      return await task();
    } finally {
      busy = false;
    }
  };

  /** Runs one setup step under the lock; errors land in the state, and a cancel leaves no error. */
  const run = (task: (gen: number) => Promise<void>): Promise<void> =>
    exclusive(async () => {
      const gen = ++generation;
      try {
        await task(gen);
      } catch (err) {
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
            }
          }
          changed();
        }
        if (!(err instanceof Cancelled)) throw err;
      }
    });

  /** Sign in in the browser; resolves once the browser is open (the rest runs when Cloudflare calls back). */
  const browserSignIn = async (): Promise<void> => {
    if (opts.clientId === null) throw new Error(NO_OAUTH_TEXT);
    if (!opts.sharingOn()) throw new Error(SHARING_OFF_TEXT);
    if (!opts.store.hasOsKeychain()) throw new Error(KEYCHAIN_TEXT);
    if (busy) throw new Error(BUSY_TEXT);
    const clientId = opts.clientId;
    clearBrowser();
    const gen = ++generation;
    const pkce = newCloudflarePkce();
    const server = await startCloudflareLoopback(
      pkce.state,
      async (cb) => {
        if (gen !== generation) return 'failed';
        // The listener closes itself once this answer's page is sent; closing it here would cut that page off.
        if (browserTimer !== null) clearTimeout(browserTimer);
        browserTimer = null;
        loopback = null;
        opts.focusApp?.();
        if (cb.kind === 'error') {
          phase = 'idle';
          lastError =
            cb.error === 'access_denied' ? SIGN_IN_CANCELLED_TEXT : `Cloudflare sign-in failed (${cb.error}).`;
          changed();
          return 'failed';
        }
        let tokens: CloudflareTokens;
        try {
          tokens = await exchangeCloudflareCode({
            clientId,
            code: cb.code,
            verifier: pkce.verifier,
            ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}),
            now,
          });
        } catch (err) {
          phase = 'idle';
          lastError = errorText(err);
          changed();
          return 'failed';
        }
        if (gen !== generation) return 'failed';
        void run((deployGen) => deploy({ auth: 'oauth', oauth: tokens }, deployGen)).catch(() => {});
        return 'connected';
      },
      opts.loopbackPort !== undefined ? { port: opts.loopbackPort } : undefined,
    );
    loopback = server;
    phase = 'browser';
    lastError = null;
    browserTimer = setTimeout(() => {
      if (gen !== generation || phase !== 'browser') return;
      clearBrowser();
      generation += 1;
      phase = 'idle';
      lastError = SIGN_IN_TIMED_OUT_TEXT;
      changed();
    }, BROWSER_WAIT_MS);
    browserTimer.unref?.();
    changed();
    try {
      await opts.openExternal(cloudflareAuthUrl({ clientId, pkce }));
    } catch (err) {
      clearBrowser();
      generation += 1;
      phase = 'idle';
      changed();
      throw err;
    }
  };

  const redeployIfOld = (config: CloudflareRelayConfig): void => {
    if (config.deployedVersion === RELAY_VERSION || busy || redeployTried === RELAY_VERSION) return;
    redeployTried = RELAY_VERSION;
    void run(async (gen) => {
      const creds = await credentials.get();
      if (creds === null) {
        needsSignIn = true;
        changed();
        return;
      }
      await deploy(creds, gen);
    }).catch(() => {});
  };

  function sync(): void {
    if (disposed) return;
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

  const status = (): CloudflareStatus => {
    if (phase === 'browser') return 'browser';
    if (phase === 'deploying') return 'deploying';
    const config = opts.store.getCloudflareConfig();
    const setUp = config !== null && opts.store.getCloudflareSecrets() !== null;
    if (!opts.sharingOn()) return 'sharing-off';
    if (!setUp) return lastError !== null ? 'error' : 'not-set-up';
    if (needsSignIn) return 'needs-sign-in';
    if (lastError !== null || refused()) return 'error';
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

  return {
    getState(): CloudflareState {
      const config = opts.store.getCloudflareConfig();
      const setUp = config !== null && opts.store.getCloudflareSecrets() !== null;
      const current = status();
      const progress =
        current === 'deploying'
          ? 0.5
          : current === 'connecting' && phase === 'connecting'
            ? 0.85
            : current === 'warming'
              ? 0.9
              : null;
      const error = lastError ?? (refused() ? relayKeyRefusedText(opts.deviceKind) : null);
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
      if (!opts.sharingOn()) throw new Error(SHARING_OFF_TEXT);
      clearBrowser();
      await run((gen) => deploy({ auth: 'token', apiToken: token.trim() }, gen));
    },

    async retry(): Promise<void> {
      lastError = null;
      const config = opts.store.getCloudflareConfig();
      if (config === null) {
        changed();
        return;
      }
      await run(async (gen) => {
        const creds = await credentials.get();
        if (creds === null) {
          needsSignIn = true;
          changed();
          return;
        }
        await deploy(creds, gen);
      });
    },

    cancel(): void {
      if (phase === 'idle') return;
      clearBrowser();
      generation += 1;
      phase = 'idle';
      changed();
    },

    async turnOff(): Promise<void> {
      await exclusive(async () => {
        clearBrowser();
        generation += 1;
        phase = 'idle';
        const config = opts.store.getCloudflareConfig();
        if (config !== null) {
          // Nothing is forgotten here until Cloudflare has deleted the relay, or answers that it is gone.
          const signInFirst = (): Error => {
            needsSignIn = true;
            changed();
            return new Error(SIGN_IN_TO_TURN_OFF_TEXT);
          };
          let creds: CloudflareCredentials | null;
          try {
            creds = await credentials.get();
          } catch {
            throw new Error(DELETE_FAILED_TEXT);
          }
          if (creds === null) throw signInFirst();
          try {
            await deleteRelayScript(apiFor(tokenOf(creds)), config.accountId, config.scriptName);
          } catch (err) {
            if (err instanceof CloudflareApiError && err.kind === 'auth') throw signInFirst();
            throw new Error(DELETE_FAILED_TEXT);
          }
          const secrets = opts.store.getCloudflareSecrets();
          const refreshToken =
            creds.auth === 'oauth' ? creds.oauth.refreshToken : (secrets?.oauth?.refreshToken ?? null);
          if (refreshToken !== null && opts.clientId !== null) {
            const revoke = {
              clientId: opts.clientId,
              token: refreshToken,
              ...(opts.fetch !== undefined ? { fetch: opts.fetch } : {}),
            };
            // The refresh token is forgotten below, so a grant left now keeps Workers access with nothing to end it.
            let outcome = await revokeCloudflareToken(revoke);
            for (const wait of REVOKE_WAITS_MS) {
              if (outcome !== 'try-again') break;
              await new Promise<void>((resolve) => {
                setTimeout(resolve, wait);
              });
              outcome = await revokeCloudflareToken(revoke);
            }
          }
        }
        stopConnector();
        await opts.store.setCloudflare(null, null);
        lastError = null;
        needsSignIn = false;
        signInText = null;
        limitResetsAt = null;
        redeployTried = '';
        changed();
      });
    },

    sync,

    dispose(): void {
      disposed = true;
      generation += 1;
      clearFresh();
      clearBrowser();
      stopConnector();
    },
  };
}
