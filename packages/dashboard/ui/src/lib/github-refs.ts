/**
 * The page's store of what GitHub says about the refs its links show, and the only cache of it: the host keeps
 * nothing. Links ask by key when they mount, and a hover card when it opens; the keys of one burst go out together, 12
 * per `GET /api/github/refs`, at most 2 requests at once. How long an answer holds follows its status (see
 * {@link ttlOf}). A link that mounts after that asks again; a link still on screen whose last answer was not rich asks
 * again when it runs out (one timer for the whole store). Stale while revalidate: a rich answer stays drawn while its
 * key is asked again, and through an answer that is `failed`, `refused` or `unasked` under an `error` sign-in check;
 * only `missing` or a lost sign-in drops it. A new rich answer equal to the one drawn keeps the drawn object, so the
 * link neither draws again nor fades in again. An answer made with no sign-in turns every rich entry into a plain one,
 * and one made under another account drops every entry.
 */

import { useCallback, useEffect, useSyncExternalStore } from 'react';

import { getJson } from './api';
import { getConnectionGeneration, subscribeConnection } from './connection';
import {
  GH_REFS_MAX,
  GH_REFS_PARAM,
  type GhAuthKind,
  type GhAuthState,
  type GhRefInfo,
  type GhRefResult,
  type GhRefsResponse,
} from './github-types';

const FRESH_MS = 5 * 60_000;
const MISSING_MS = 10 * 60_000;
const REFUSED_MS = 5 * 60_000;
const REFUSED_MAX_MS = 60 * 60_000;
/** A failed ref, a failed request, and a key asked under no sign-in. */
const RETRY_MS = 60_000;
const BURST_MS = 50;
const FAILED: GhRefResult = { status: 'failed' };
const MAX_REQUESTS = 2;
const MAX_ENTRIES = 2000;

/** The status of a key's last answer; `request-failed` when the request itself got no answer. */
type Outcome = GhRefResult['status'] | 'request-failed';

interface Entry {
  at: number;
  /** The last rich answer, kept through a later answer that is not a sure one. */
  info: GhRefInfo | null;
  /** How long the entry holds before its key is asked again. */
  ttl: number;
  outcome: Outcome;
  /** The sign-in state the answer was made under; null: the request failed. */
  auth: GhAuthKind | null;
}

/** Where a key stands, for a card's note: `idle` is not asked yet. */
export type GhRefStatus =
  | 'rich'
  | 'asking'
  | 'idle'
  | 'missing'
  | 'refused'
  | 'signed-out'
  | 'not-installed'
  | 'outdated'
  | 'failed';

const entries = new Map<string, Entry>();
const queued = new Set<string>();
const asking = new Set<string>();
/** Mounted links and open cards that look their key up, by key. */
const wanted = new Map<string, number>();
/** Listeners of a key's status, apart from its answer's, so a link does not draw again when its key is queued. */
const statusListeners = new Map<string, Set<() => void>>();
const listeners = new Map<string, Set<() => void>>();
let timer: ReturnType<typeof setTimeout> | null = null;
let retry: ReturnType<typeof setTimeout> | null = null;
let retryAt = 0;
let requests = 0;
/** Raised by every reset: an answer from before it is dropped. */
let epoch = 0;
let lastAuth: { kind: GhAuthKind; login: string | null } | null = null;
/** The sign-in state the last answer was made under. */
let answeredUnder: GhAuthKind | null = null;
/** The account the last signed-in answer was made under. */
let answeredLogin: string | null = null;
let connection: number | null = null;

function notifyStatus(key: string): void {
  for (const listener of statusListeners.get(key) ?? []) listener();
}

function notify(key: string): void {
  for (const listener of listeners.get(key) ?? []) listener();
  notifyStatus(key);
}

function store(key: string, info: GhRefInfo | null, ttl: number, outcome: Outcome, auth: GhAuthKind | null): void {
  entries.delete(key);
  entries.set(key, { at: Date.now(), info, ttl, outcome, auth });
  if (entries.size > MAX_ENTRIES) {
    const oldest = entries.keys().next();
    if (oldest.done !== true) entries.delete(oldest.value);
  }
  notify(key);
}

function schedule(): void {
  if (timer !== null || queued.size === 0) return;
  timer = setTimeout(flush, BURST_MS);
}

function want(key: string): void {
  if (queued.has(key) || asking.has(key)) return;
  const entry = entries.get(key);
  if (entry !== undefined && Date.now() - entry.at < entry.ttl) return;
  queued.add(key);
  notifyStatus(key);
  schedule();
}

/** Arms the store's one retry timer for a mounted link whose last answer was not rich, unless it fires sooner. */
function retryLater(key: string): void {
  const entry = entries.get(key);
  if (entry === undefined || entry.outcome === 'rich' || !wanted.has(key) || queued.has(key) || asking.has(key)) return;
  const due = entry.at + entry.ttl;
  if (retry !== null) {
    if (retryAt <= due) return;
    clearTimeout(retry);
  }
  retryAt = due;
  retry = setTimeout(retryNulls, Math.max(0, due - Date.now()));
}

function retryNulls(): void {
  retry = null;
  for (const key of wanted.keys()) {
    const entry = entries.get(key);
    if (entry === undefined || entry.outcome === 'rich') continue;
    want(key);
    retryLater(key);
  }
}

/**
 * How long an answer holds: a refusal until the reset GitHub names (1 minute to 1 hour), else by status. A rich commit
 * does not change but is asked again too: the answer that comes back is how the page sees another account.
 */
function ttlOf(result: GhRefResult | null, now: number): number {
  switch (result?.status) {
    case 'rich':
      return FRESH_MS;
    case 'missing':
      return MISSING_MS;
    case 'refused':
      return result.resetAt === null ? REFUSED_MS : Math.min(REFUSED_MAX_MS, Math.max(RETRY_MS, result.resetAt - now));
    default:
      return RETRY_MS;
  }
}

/** One key's answer; a rich entry outlives an answer that is not sure (stale while revalidate). */
function settle(key: string, result: GhRefResult | null, auth: GhAuthKind | null): void {
  const ttl = ttlOf(result, Date.now());
  if (result?.status === 'rich') {
    const drawn = entries.get(key)?.info ?? null;
    const same = drawn !== null && JSON.stringify(drawn) === JSON.stringify(result.info);
    store(key, same ? drawn : result.info, ttl, 'rich', auth);
    return;
  }
  const outcome: Outcome = result === null ? 'request-failed' : result.status;
  const signedOut = auth !== null && auth !== 'signed-in' && auth !== 'error';
  const keep = outcome !== 'missing' && !signedOut ? (entries.get(key)?.info ?? null) : null;
  store(key, keep, ttl, outcome, auth);
}

function flush(): void {
  timer = null;
  while (requests < MAX_REQUESTS && queued.size > 0) {
    const keys: string[] = [];
    for (const key of queued) {
      keys.push(key);
      if (keys.length === GH_REFS_MAX) break;
    }
    for (const key of keys) {
      queued.delete(key);
      asking.add(key);
    }
    send(keys);
  }
}

function send(keys: readonly string[]): void {
  requests += 1;
  const sentEpoch = epoch;
  const params = new URLSearchParams();
  for (const key of keys) params.append(GH_REFS_PARAM, key);
  const done = (answer: GhRefsResponse | null): void => {
    requests -= 1;
    if (
      sentEpoch === epoch &&
      answer?.auth === 'signed-in' &&
      answeredLogin !== null &&
      answer.login !== answeredLogin
    ) {
      // Another account (`gh auth switch`): what the page holds is the old account's.
      reset();
    } else if (sentEpoch === epoch) {
      if (answer !== null) answeredUnder = answer.auth;
      if (answer?.auth === 'signed-in') answeredLogin = answer.login;
      const refs = answer?.refs ?? {};
      for (const key of keys) {
        asking.delete(key);
        const result: GhRefResult = Object.hasOwn(refs, key) ? (refs[key] ?? FAILED) : FAILED;
        settle(key, answer === null ? null : result, answer?.auth ?? null);
      }
      for (const key of keys) retryLater(key);
      if (answer !== null && answer.auth !== 'signed-in' && answer.auth !== 'error') {
        // Collected first: `store` moves a key to the end of the map.
        const rich: string[] = [];
        for (const [key, entry] of entries) if (entry.info !== null) rich.push(key);
        for (const key of rich) {
          store(key, null, RETRY_MS, 'unasked', answer.auth);
          retryLater(key);
        }
      }
    }
    flush();
  };
  getJson<GhRefsResponse>(`/github/refs?${params.toString()}`).then(done, () => done(null));
}

function reset(): void {
  epoch += 1;
  if (retry !== null) clearTimeout(retry);
  retry = null;
  entries.clear();
  queued.clear();
  asking.clear();
  answeredUnder = null;
  answeredLogin = null;
  for (const key of listeners.keys()) notify(key);
  for (const key of statusListeners.keys()) notifyStatus(key);
  for (const key of wanted.keys()) want(key);
}

function watchConnection(): void {
  if (connection !== null) return;
  connection = getConnectionGeneration();
  subscribeConnection(() => {
    const now = getConnectionGeneration();
    if (now === connection) return;
    connection = now;
    lastAuth = null;
    reset();
  });
}

function subscribeIn(map: Map<string, Set<() => void>>, key: string, listener: () => void): () => void {
  let set = map.get(key);
  if (set === undefined) {
    set = new Set();
    map.set(key, set);
  }
  set.add(listener);
  return () => {
    set.delete(listener);
    if (set.size === 0) map.delete(key);
  };
}

function statusOf(key: string): GhRefStatus {
  const entry = entries.get(key);
  if (entry !== undefined && entry.info !== null) return 'rich';
  if (queued.has(key) || asking.has(key)) return 'asking';
  if (entry === undefined) return 'idle';
  switch (entry.outcome) {
    case 'missing':
    case 'refused':
      return entry.outcome;
    case 'unasked':
      return entry.auth === 'signed-out' || entry.auth === 'not-installed' || entry.auth === 'outdated'
        ? entry.auth
        : 'failed';
    default:
      return 'failed';
  }
}

function mountWant(key: string): () => void {
  watchConnection();
  wanted.set(key, (wanted.get(key) ?? 0) + 1);
  want(key);
  retryLater(key);
  return () => {
    const left = (wanted.get(key) ?? 1) - 1;
    if (left > 0) wanted.set(key, left);
    else wanted.delete(key);
  };
}

/**
 * The sign-in state Settings read: when its kind or login is not the last one seen, every entry is dropped, rich links
 * fall back to the address alone, and mounted links ask again. A state with the kind and login seen last changes
 * nothing.
 */
export function githubAuthChanged(state: GhAuthState): void {
  const seen = lastAuth;
  lastAuth = { kind: state.kind, login: state.login };
  const same =
    seen === null
      ? answeredUnder === null ||
        (answeredUnder === state.kind && (answeredLogin === null || answeredLogin === state.login))
      : seen.kind === state.kind && seen.login === state.login;
  if (!same) reset();
}

/** A Recheck answered: every entry is dropped, even when the state is the same, so mounted links ask again. */
export function githubRechecked(state: GhAuthState): void {
  lastAuth = { kind: state.kind, login: state.login };
  reset();
}

/** What GitHub says about `key`, or null (not asked yet, or no answer); asks while `lookup` is true. */
export function useGithubRef(key: string, lookup: boolean): GhRefInfo | null {
  const subscribe = useCallback((listener: () => void) => subscribeIn(listeners, key, listener), [key]);
  const info = useSyncExternalStore(
    subscribe,
    () => entries.get(key)?.info ?? null,
    () => null,
  );
  useEffect(() => {
    if (!lookup) return undefined;
    return mountWant(key);
  }, [key, lookup]);
  return info;
}

/** Where `key` stands: answered rich, being asked, not asked yet, or why it has no rich answer. Asks nothing. */
export function useGithubRefStatus(key: string): GhRefStatus {
  const subscribe = useCallback((listener: () => void) => subscribeIn(statusListeners, key, listener), [key]);
  return useSyncExternalStore(
    subscribe,
    () => statusOf(key),
    () => 'idle',
  );
}
