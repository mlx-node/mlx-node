/** The engine of the paired Portato host the Remote Engine uses: the words of one that is off, and Start and Stop. */

import { useSyncExternalStore } from 'react';

import { DashboardApiError, getJson, mutate } from './api';
import { fill } from './chat-strings';
import { ENGINE } from './engine-strings';
import { errMessage } from './errors';
import {
  type ActiveRemoteConnection,
  activeHostName,
  connectRemoteHost,
  currentRemoteState,
  type ManagedHostInfo,
  REMOTE_ENGINE_START_WAIT_MS,
  type RemoteEngineOffReason,
  type RemoteState,
} from './remote';
import { toast } from './toast';
import type { EngineStatus } from './types';

const WORDS = ENGINE.host;

/** `/remote/hosts/:id/…`, the calls to one paired host. */
export function hostApiPath(hostId: string, path: string): string {
  return `/remote/hosts/${encodeURIComponent(hostId)}/${path}`;
}

export function errorReason(err: unknown): string | undefined {
  return err instanceof DashboardApiError ? err.reason : undefined;
}

export interface EngineOffWords {
  title: string;
  body: string;
}

export function engineOffWords(reason: RemoteEngineOffReason, host: string): EngineOffWords {
  const words = WORDS.off[reason];
  return { title: fill(words.title, { host }), body: words.body };
}

export function hostTooOldWords(host: string): EngineOffWords {
  return { title: fill(WORDS.tooOld.title, { host }), body: WORDS.tooOld.body };
}

/** The state after `Remote engine ·` in the host pill and the sidebar. */
export function engineOffState(reason: RemoteEngineOffReason): string {
  return WORDS.state[reason];
}

export interface ConnectProblem extends EngineOffWords {
  tone: 'warning' | 'danger';
  /** The button that connects with `startEngine`; null when nothing here can start that engine. */
  start: string | null;
}

function isOffReason(reason: string | undefined): reason is RemoteEngineOffReason {
  return reason !== undefined && Object.hasOwn(WORDS.off, reason);
}

/** What a refused `connect` to `host` reads as. */
export function connectProblem(err: unknown, host: string): ConnectProblem {
  const reason = errorReason(err);
  if (isOffReason(reason))
    return { tone: 'warning', ...engineOffWords(reason, host), start: WORDS.startAction[reason] };
  if (reason === 'host-too-old') return { tone: 'warning', ...hostTooOldWords(host), start: null };
  return { tone: 'danger', title: WORDS.connectFailed, body: errMessage(err), start: null };
}

/** A later connect, a Forget or a quit ended this wait for the engine; what it was for is gone. */
export function isSupersededStart(err: unknown): boolean {
  return err instanceof DashboardApiError && err.code === 'E_CONFLICT' && err.reason === undefined;
}

type EngineAction = 'start' | 'stop';

interface PendingAction {
  hostId: string;
  action: EngineAction;
}

const POLL_MS = 2_000;
/** A host keeps its old `failed` this long after it accepted a start. */
const START_SETTLE_MS = 3_000;
/** The Remote Engine's own health check reads the new state within this. */
const FOLLOW_MS = 15_000;

let pending: PendingAction | null = null;
const listeners = new Set<() => void>();

function setPending(next: PendingAction | null): void {
  pending = next;
  for (const listener of listeners) listener();
}

function finish(run: PendingAction): void {
  if (pending === run) setPending(null);
}

function subscribePending(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getPending(): PendingAction | null {
  return pending;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** The Remote Engine shows what `run` asked for, or it no longer uses that host. */
function settled(run: PendingAction, active: ActiveRemoteConnection | undefined): boolean {
  if (active?.mode !== 'remote-engine' || active.hostId !== run.hostId) return true;
  return run.action === 'start'
    ? active.status === 'connected' && active.engineOff === undefined
    : active.status !== 'connected' || active.engineOff !== undefined;
}

/** An action is under way that `active` does not show yet. */
function busy(active: ActiveRemoteConnection): boolean {
  return pending !== null && !settled(pending, active);
}

function reportStartProblem(err: unknown, host: string): void {
  const problem = connectProblem(err, host);
  toast.error(problem.tone === 'danger' ? fill(WORDS.startFailed, { host }) : problem.title, {
    description: problem.body,
  });
}

async function followStart(run: PendingAction, host: string): Promise<void> {
  const startedAt = Date.now();
  let sawStarting = false;
  while (pending === run) {
    await sleep(POLL_MS);
    const waited = Date.now() - startedAt;
    if (pending !== run || settled(run, currentRemoteState()?.active)) break;
    if (waited >= REMOTE_ENGINE_START_WAIT_MS + FOLLOW_MS) break;
    const engine = await getJson<ManagedHostInfo>(hostApiPath(run.hostId, 'host')).then(
      (info) => info.engine,
      () => undefined,
    );
    if (pending !== run) break;
    if (engine === 'starting') sawStarting = true;
    const off: RemoteEngineOffReason | null =
      engine === 'remote-engine'
        ? 'host-uses-remote-engine'
        : engine === 'failed' && (sawStarting || waited >= START_SETTLE_MS)
          ? 'engine-failed'
          : engine === 'stopped' && sawStarting
            ? 'engine-stopped'
            : null;
    if (off === null) continue;
    const words = engineOffWords(off, host);
    toast.error(words.title, { description: words.body });
    break;
  }
  finish(run);
}

async function followStop(run: PendingAction): Promise<void> {
  const startedAt = Date.now();
  while (pending === run && Date.now() - startedAt < REMOTE_ENGINE_START_WAIT_MS) {
    await sleep(POLL_MS);
    if (settled(run, currentRemoteState()?.active)) break;
  }
  finish(run);
}

/** Starts the engine of the host in use. The Remote Engine is up again by itself once that engine serves. */
export async function startHostEngine(remote: RemoteState): Promise<void> {
  const { active } = remote;
  if (busy(active) || active.hostId === null) return;
  const host = activeHostName(remote);
  const run: PendingAction = { hostId: active.hostId, action: 'start' };
  setPending(run);
  try {
    // With no local proxy (the app started while that engine was off) nothing asks the host again: a connect does.
    if (typeof active.localProxyUrl !== 'string') {
      await connectRemoteHost({ mode: 'remote-engine', hostId: run.hostId, startEngine: true });
      finish(run);
      return;
    }
    await mutate('POST', hostApiPath(run.hostId, 'engine/start'));
  } catch (err) {
    if (errorReason(err) !== 'outcome-unknown') {
      finish(run);
      if (!isSupersededStart(err)) reportStartProblem(err, host);
      return;
    }
  }
  await followStart(run, host);
}

/** Stops the engine of the host in use; rejects with the host's refusal. */
export async function stopHostEngine(remote: RemoteState): Promise<void> {
  const { hostId } = remote.active;
  if (busy(remote.active) || hostId === null) return;
  const run: PendingAction = { hostId, action: 'stop' };
  setPending(run);
  try {
    await mutate('POST', hostApiPath(hostId, 'engine/stop'));
  } catch (err) {
    if (errorReason(err) !== 'outcome-unknown') {
      finish(run);
      throw err;
    }
  }
  void followStop(run);
}

/** The action under way on the engine of the host in use, until the Remote Engine shows its result. */
export function useHostEngineAction(remote: RemoteState | null): EngineAction | null {
  const run = useSyncExternalStore(subscribePending, getPending, getPending);
  return run === null || remote === null || settled(run, remote.active) ? null : run.action;
}

const OFF_STATUS: Record<RemoteEngineOffReason, EngineStatus> = {
  'engine-stopped': 'stopped',
  'engine-starting': 'starting',
  'engine-failed': 'failed',
  'host-uses-remote-engine': 'stopped',
};

export interface HostEngineOff {
  reason: RemoteEngineOffReason;
  status: EngineStatus;
  words: EngineOffWords;
}

/** Why the host of the Remote Engine serves no model now; null while it serves or cannot be reached. */
export function useHostEngineOff(remote: RemoteState | null): HostEngineOff | null {
  const action = useHostEngineAction(remote);
  if (remote === null || remote.active.mode !== 'remote-engine' || remote.active.engineOff === undefined) return null;
  const reason = action === 'start' ? 'engine-starting' : remote.active.engineOff;
  return { reason, status: OFF_STATUS[reason], words: engineOffWords(reason, activeHostName(remote)) };
}

/**
 * The toast of a refused connect to `host`. Its button runs `start`, which connects again with `startEngine` and shows
 * its own result; the toast says what runs until then.
 */
export function toastConnectProblem(err: unknown, host: string, start: () => Promise<void>): void {
  const problem = connectProblem(err, host);
  const run = (id: string): void => {
    const title = fill(WORDS.connecting, { host });
    toast.update(id, { type: 'loading', title, description: undefined, action: undefined });
    void start().finally(() => toast.dismiss(id));
  };
  toast.error(problem.title, {
    description: problem.body,
    ...(problem.start === null ? {} : { action: { label: problem.start, onClick: run } }),
  });
}
