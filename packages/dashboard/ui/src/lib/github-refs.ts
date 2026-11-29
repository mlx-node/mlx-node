/**
 * The page's store of what GitHub says about the refs its chips show. Chips ask by key when they mount; the keys of
 * one burst go out together, 12 per `GET /api/github/refs`, at most 2 requests at once. A rich answer is kept for 5
 * minutes, a `null` (a failed request included) for 1 minute. A chip that mounts after that asks again; a chip still
 * on screen asks again when its `null` entry runs out (one timer for the whole store), so a failing ref asks at most
 * once a minute. An answer made with no sign-in turns every rich entry into a `null` one.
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
  type GhRefsResponse,
} from './github-types';

const FRESH_MS = 5 * 60_000;
/**
 * Every `null`, a signed-in one too: it may be a lookup still running past the host's 12 s wait, which the host then
 * answers from its own cache. The host keeps a sure `null` (a 404, a missing sign-in) longer, so asking runs no `gh`.
 */
const NULL_MS = 60_000;
const BURST_MS = 50;
const MAX_REQUESTS = 2;
const MAX_ENTRIES = 2000;

interface Entry {
  at: number;
  info: GhRefInfo | null;
  /** How long the entry holds before its key is asked again. */
  ttl: number;
}

const entries = new Map<string, Entry>();
const queued = new Set<string>();
const asking = new Set<string>();
/** Mounted chips that look their key up, by key. */
const wanted = new Map<string, number>();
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
let connection: number | null = null;

function notify(key: string): void {
  for (const listener of listeners.get(key) ?? []) listener();
}

function store(key: string, info: GhRefInfo | null, ttl: number): void {
  entries.delete(key);
  entries.set(key, { at: Date.now(), info, ttl });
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
  schedule();
}

/** Arms the store's one retry timer for the `null` entry of a mounted chip, unless it already fires sooner. */
function retryLater(key: string): void {
  const entry = entries.get(key);
  if (entry?.info !== null || !wanted.has(key) || queued.has(key) || asking.has(key)) return;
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
    if (entries.get(key)?.info !== null) continue;
    want(key);
    retryLater(key);
  }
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
    if (sentEpoch === epoch) {
      if (answer !== null) answeredUnder = answer.auth;
      const refs = answer?.refs ?? {};
      for (const key of keys) {
        asking.delete(key);
        const info = Object.hasOwn(refs, key) ? (refs[key] ?? null) : null;
        store(key, info, info === null ? NULL_MS : FRESH_MS);
      }
      for (const key of keys) retryLater(key);
      if (answer !== null && answer.auth !== 'signed-in' && answer.auth !== 'error') {
        // Collected first: `store` moves a key to the end of the map.
        const rich: string[] = [];
        for (const [key, entry] of entries) if (entry.info !== null) rich.push(key);
        for (const key of rich) {
          store(key, null, NULL_MS);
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
  for (const key of listeners.keys()) notify(key);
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

function subscribeKey(key: string, listener: () => void): () => void {
  let set = listeners.get(key);
  if (set === undefined) {
    set = new Set();
    listeners.set(key, set);
  }
  set.add(listener);
  return () => {
    set.delete(listener);
    if (set.size === 0) listeners.delete(key);
  };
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
 * The sign-in state Settings read: when its kind or login is not the last one seen, every entry is dropped, rich chips
 * fall back to the address alone, and mounted chips ask again. A state with the kind and login seen last changes
 * nothing.
 */
export function githubAuthChanged(state: GhAuthState): void {
  const seen = lastAuth;
  lastAuth = { kind: state.kind, login: state.login };
  const same =
    seen === null
      ? answeredUnder === null || answeredUnder === state.kind
      : seen.kind === state.kind && seen.login === state.login;
  if (!same) reset();
}

/** A Recheck answered: the host dropped its answers, so every entry is dropped too, even when the state is the same. */
export function githubRechecked(state: GhAuthState): void {
  lastAuth = { kind: state.kind, login: state.login };
  reset();
}

/** What GitHub says about `key`, or null (not asked yet, or no answer); asks when `lookup` is true. */
export function useGithubRef(key: string, lookup: boolean): GhRefInfo | null {
  const subscribe = useCallback((listener: () => void) => subscribeKey(key, listener), [key]);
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
