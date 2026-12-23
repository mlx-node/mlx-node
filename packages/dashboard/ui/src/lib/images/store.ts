/**
 * The pictures, the runs and what came of them. One stream for the whole window (the shell reads the runs, the page
 * reads everything), on the pattern of `live.ts`: it is open while someone reads it, and a reconnect opens it again on
 * the new port.
 */

import { useCallback, useEffect, useSyncExternalStore } from 'react';

import { getJson, subscribeImages } from '../api';
import { getConnectionGeneration, getTransportUp, subscribeConnection } from '../connection';
import { errMessage } from '../errors';
import { currentRemoteState, draftScopeForRemote, onRemoteState } from '../remote';
import type { ImageFailure, ImageJob, ImageRecord, ImagesEvent, ImagesState } from './types';

interface Stream {
  jobs: ImageJob[];
  failures: ImageFailure[];
  images: ImageRecord[] | null;
  timings: ImagesState['timings'] | null;
}

/** How a run ended: its picture, its failure, or neither (it was stopped). */
export type ImageOutcome =
  | { kind: 'done'; job: ImageJob; record: ImageRecord; at: number }
  | { kind: 'failed'; job: ImageJob; failure: ImageFailure }
  | { kind: 'stopped'; job: ImageJob };

let base: ImagesState | null = null;
let baseError: string | null = null;
let loading = false;
let reloadWanted = false;
let baseReaders = 0;
let stream: Stream | null = null;
/** The device `stream` is of, null until the new port told it. */
let device: string | null = null;
/** What each device showed last. When it is connected again, its first event tells how those runs ended. */
const carried = new Map<string, Stream>();
let merged: ImagesState | null = null;

const listeners = new Set<() => void>();
const outcomeListeners = new Set<(outcome: ImageOutcome) => void>();
const outcomes = new Map<string, ImageOutcome>();
/** The run each new picture came from, by the picture's id. */
const runsOf = new Map<string, { job: ImageJob; at: number }>();
/** The tile of a run stays the tile of the family it starts: family id to run id. */
const tileKeys = new Map<string, string>();
/** When the drawing of a run began on this window's clock, for the time shown while it draws. */
const drawnSince = new Map<string, number>();
/** When this window first saw the run load its model. The host gives no time for it. */
const loadingSince = new Map<string, number>();
/** When this window first saw the run rewrite its prompt. */
const rewritingSince = new Map<string, number>();
let unsubscribe: (() => void) | null = null;
let boundGeneration = getConnectionGeneration();
let detach: (() => void) | null = null;

const NO_JOBS: readonly ImageJob[] = [];

function notify(): void {
  if (base === null) merged = null;
  else {
    merged =
      stream === null
        ? base
        : {
            ...base,
            jobs: stream.jobs,
            failures: stream.failures,
            images: stream.images ?? base.images,
            timings: stream.timings ?? base.timings,
          };
  }
  for (const listener of listeners) listener();
}

function settle(outcome: ImageOutcome): void {
  outcomes.set(outcome.job.id, outcome);
  drawnSince.delete(outcome.job.id);
  loadingSince.delete(outcome.job.id);
  rewritingSince.delete(outcome.job.id);
  if (outcome.kind === 'done') {
    const { job, record } = outcome;
    runsOf.set(record.id, { job, at: outcome.at });
    const first = !(stream?.images ?? []).some(
      (item) => item.familyId === record.familyId && item.id !== record.id && item.kind !== 'import',
    );
    if (first) tileKeys.set(record.familyId, job.id);
  }
  for (const listener of outcomeListeners) listener(outcome);
}

/**
 * The event that ends a run also brings what came of it: its failure, or its picture, which has the run's id. With
 * neither, the run was stopped.
 */
function follow(before: Stream, event: Pick<Stream, 'jobs' | 'failures'> & { images?: ImageRecord[] | null }): void {
  const jobs = new Set(event.jobs.map((job) => job.id));
  for (const job of before.jobs) {
    if (jobs.has(job.id)) continue;
    const failure = event.failures.find((item) => item.job.id === job.id);
    const record = event.images?.find((item) => item.id === job.id);
    if (failure !== undefined) settle({ kind: 'failed', job, failure });
    else if (record !== undefined) settle({ kind: 'done', job, record, at: Date.now() });
    else settle({ kind: 'stopped', job });
  }
}

/** Tells how the runs ended that this device had before the connection was lost. Waits until the device is known. */
function followCarried(): boolean {
  const remote = currentRemoteState();
  if (device !== null || stream === null || remote === null) return false;
  device = draftScopeForRemote(remote);
  const before = carried.get(device);
  carried.delete(device);
  if (before === undefined) return false;
  follow(before, stream);
  return true;
}

/** The device the runs are of, null while the connected one is not known yet. */
export function imagesDevice(): string | null {
  return device;
}

function onEvent(event: ImagesEvent): void {
  const before = stream;
  for (const job of event.jobs) {
    if (job.status === 'loading' && !loadingSince.has(job.id)) loadingSince.set(job.id, Date.now());
    if (job.status === 'rewriting' && !rewritingSince.has(job.id)) rewritingSince.set(job.id, Date.now());
    if (job.status !== 'drawing' || drawnSince.has(job.id)) continue;
    const now = Date.now();
    const began = job.step === 0 ? job.stepStartedAt : job.startedAt;
    drawnSince.set(job.id, Math.min(now, began ?? now));
  }
  stream = {
    jobs: event.jobs,
    failures: event.failures,
    images: event.images ?? stream?.images ?? null,
    timings: event.timings ?? stream?.timings ?? null,
  };
  if (before !== null) follow(before, event);
  followCarried();
  notify();
}

function close(): void {
  unsubscribe?.();
  unsubscribe = null;
}

function load(): void {
  if (loading) {
    reloadWanted = true;
    return;
  }
  loading = true;
  const generation = getConnectionGeneration();
  getJson<ImagesState>('/images/state')
    .then(
      (state) => {
        if (generation !== getConnectionGeneration()) return;
        base = state;
        baseError = null;
      },
      (error: unknown) => {
        if (generation === getConnectionGeneration()) baseError = errMessage(error);
      },
    )
    .finally(() => {
      loading = false;
      notify();
      if (!reloadWanted) return;
      reloadWanted = false;
      if (baseReaders > 0) load();
    });
}

function sync(): void {
  const generation = getConnectionGeneration();
  if (generation !== boundGeneration) {
    boundGeneration = generation;
    close();
    if (stream !== null && device !== null) carried.set(device, stream);
    device = null;
    stream = null;
    base = null;
    baseError = null;
    drawnSince.clear();
    loadingSince.clear();
    rewritingSince.clear();
    notify();
    if (baseReaders > 0) load();
  }
  if (listeners.size === 0) {
    close();
    return;
  }
  if (unsubscribe !== null || !getTransportUp()) return;
  try {
    unsubscribe = subscribeImages(onEvent);
  } catch {
    unsubscribe = null;
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  // The generation is bumped before the new client exists; subscribe once `connectDashboardApi` returned.
  if (detach === null) {
    const offConnection = subscribeConnection(() => queueMicrotask(sync));
    const offRemote = onRemoteState(() => {
      if (followCarried()) notify();
    });
    detach = () => {
      offConnection();
      offRemote();
    };
  }
  sync();
  return () => {
    listeners.delete(listener);
    if (listeners.size > 0) return;
    close();
    stream = null;
    detach?.();
    detach = null;
  };
}

const getMerged = (): ImagesState | null => merged;
const getError = (): string | null => baseError;
const getJobs = (): readonly ImageJob[] => stream?.jobs ?? NO_JOBS;

/** The runs alone, for the shell. Reads the stream and never asks for the page's state. */
export function useImageJobs(): readonly ImageJob[] {
  return useSyncExternalStore(subscribe, getJobs, getJobs);
}

export function reloadImages(): void {
  load();
}

export interface ImagesData {
  state: ImagesState | null;
  error: string | null;
  reload: () => void;
}

export function useImagesData(): ImagesData {
  const state = useSyncExternalStore(subscribe, getMerged, getMerged);
  const error = useSyncExternalStore(subscribe, getError, getError);
  useEffect(() => {
    baseReaders += 1;
    load();
    return () => {
      baseReaders -= 1;
    };
  }, []);
  const reload = useCallback(() => load(), []);
  return { state, error, reload };
}

/** The state now, outside React. */
export function imagesNow(): ImagesState | null {
  return merged;
}

export function outcomeOf(jobId: string): ImageOutcome | undefined {
  return outcomes.get(jobId);
}

/** The run picture `recordId` came from and when it was done, when this window saw it. */
export function runOf(recordId: string): { job: ImageJob; at: number } | undefined {
  return runsOf.get(recordId);
}

/** The React key of a family's tile: the run that started it, so the tile that drew is the tile that stays. */
export function tileKey(familyId: string): string {
  return tileKeys.get(familyId) ?? familyId;
}

/** Called once per run that ends while this window follows the stream. */
export function onImageOutcome(listener: (outcome: ImageOutcome) => void): () => void {
  outcomeListeners.add(listener);
  return () => {
    outcomeListeners.delete(listener);
  };
}

/** Milliseconds the run has drawn, without its wait and the model load; null before it draws. */
export function drawnFor(jobId: string, now: number): number | null {
  const since = drawnSince.get(jobId);
  return since === undefined ? null : Math.max(0, now - since);
}

/** Milliseconds this window has seen the run load its model; null when it does not load. */
export function loadingFor(job: ImageJob, now: number): number | null {
  const since = job.status === 'loading' ? loadingSince.get(job.id) : undefined;
  return since === undefined ? null : Math.max(0, now - since);
}

/** Milliseconds this window has seen the run rewrite its prompt; null when it does not rewrite. */
export function rewritingFor(job: ImageJob, now: number): number | null {
  const since = job.status === 'rewriting' ? rewritingSince.get(job.id) : undefined;
  return since === undefined ? null : Math.max(0, now - since);
}

/** How much of the drawing is done, 0 to 1. Between two steps it moves by the pace of the steps before. */
export function drawnShare(job: ImageJob, now: number): number {
  if (job.status === 'finishing') return 1;
  if (job.status !== 'drawing' || job.totalSteps <= 0) return 0;
  const drawn = drawnFor(job.id, now) ?? 0;
  const inStep = job.stepStartedAt === null ? 0 : Math.max(0, now - job.stepStartedAt);
  const before = Math.max(0, drawn - inStep);
  const pace = job.step > 0 ? before / job.step : (job.estimateMs ?? 0) / (job.totalSteps + 1);
  const part = pace > 0 ? Math.min(0.94, inStep / pace) : 0;
  return Math.min(1, (job.step + part) / job.totalSteps);
}
