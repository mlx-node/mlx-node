/**
 * The downloads of the picture models' parts. The host runs them one after the other, so every part is asked for at
 * once and the page can be left. This store follows them while the window lives.
 */

import { useEffect, useSyncExternalStore } from 'react';

import { getJson, mutate, subscribeDownload, type Subscription } from '../api';
import { getConnectionGeneration, getTransportUp, subscribeConnection } from '../connection';
import { errMessage } from '../errors';
import type { DownloadJob, DownloadsResponse, DownloadStartResponse } from '../types';
import { reloadImages } from './store';
import type { ImagePart, ImagesState, ImageTask } from './types';

export interface PartDownload {
  id: string;
  active: boolean;
  /** This part was paused by the user; starting it again resumes from cached files. */
  paused?: boolean;
  received: number;
  total: number;
}

export interface PartDownloads {
  parts: ReadonlyMap<string, PartDownload>;
  /** The user paused; the next start goes on from the files already here. */
  paused: boolean;
  error: string | null;
}

let snapshot: PartDownloads = { parts: new Map(), paused: false, error: null };
const listeners = new Set<() => void>();
const subscriptions = new Map<string, Subscription>();
let boundGeneration = getConnectionGeneration();
let partSlugs: ReadonlySet<string> = new Set();
/** A start that began before the last Pause asks for no more parts. */
let pauses = 0;
/** Per-slug pause counters so pausing one optional part does not affect sibling downloads. */
const slugPauses = new Map<string, number>();

function put(patch: Partial<PartDownloads>): void {
  snapshot = { ...snapshot, ...patch };
  for (const listener of listeners) listener();
}

function putPart(slug: string, part: PartDownload | null): void {
  const parts = new Map(snapshot.parts);
  if (part === null) parts.delete(slug);
  else parts.set(slug, part);
  put({ parts });
}

/** A finished job stays in the host's list until someone dismisses it. */
function dismiss(id: string): void {
  void mutate('DELETE', `/downloads/${encodeURIComponent(id)}`).catch(() => {});
}

function follow(slug: string, id: string, received: number, total: number): void {
  if (subscriptions.has(id)) return;
  putPart(slug, { id, active: true, paused: false, received, total });
  const end = (): void => {
    subscriptions.get(id)?.close();
    subscriptions.delete(id);
    dismiss(id);
    reloadImages();
  };
  const subscription = subscribeDownload(id, (event) => {
    const part = snapshot.parts.get(slug);
    if (part === undefined || part.id !== id) return;
    switch (event.type) {
      case 'start':
        putPart(slug, { ...part, total: event.totalBytes });
        return;
      case 'progress':
        putPart(slug, { ...part, received: event.jobReceivedBytes });
        return;
      case 'done':
        putPart(slug, { ...part, active: false, paused: false, received: part.total });
        end();
        return;
      case 'error':
        putPart(slug, { ...part, active: false, paused: false });
        put({ error: event.message });
        end();
        return;
      case 'cancelled':
        putPart(slug, { ...part, active: false });
        end();
        return;
    }
  });
  subscriptions.set(id, subscription);
}

function running(job: DownloadJob): boolean {
  return job.state === 'running' || job.state === 'committing';
}

function reattach(): void {
  if (getConnectionGeneration() !== boundGeneration) {
    boundGeneration = getConnectionGeneration();
    for (const subscription of subscriptions.values()) subscription.close();
    subscriptions.clear();
    slugPauses.clear();
    put({ parts: new Map(), paused: false, error: null });
  }
  if (getTransportUp() && listeners.size > 0) void adopt();
}

/** Takes over the part downloads that run already: started before a reload, or in another window. */
async function adopt(): Promise<void> {
  const generation = boundGeneration;
  const jobs = await getJson<DownloadsResponse>('/downloads').then(
    (answer) => answer.jobs,
    () => [],
  );
  if (generation !== boundGeneration) return;
  for (const job of jobs)
    if (running(job) && partSlugs.has(job.slug)) follow(job.slug, job.id, job.receivedBytes, job.totalBytes);
}

export async function startPartDownloads(slugs: readonly string[]): Promise<void> {
  const nextParts = new Map(snapshot.parts);
  for (const slug of slugs) {
    const existing = nextParts.get(slug);
    if (existing !== undefined && existing.paused === true) {
      nextParts.set(slug, { ...existing, paused: false });
    }
  }
  put({ parts: nextParts, paused: false, error: null });
  const generation = boundGeneration;
  const pausesBefore = pauses;
  const slugPausesBefore = new Map(slugs.map((slug) => [slug, slugPauses.get(slug) ?? 0]));
  for (const slug of slugs) {
    // The other parts were asked of another device, or the user paused.
    if (generation !== boundGeneration || pausesBefore !== pauses) return;
    if ((slugPauses.get(slug) ?? 0) !== slugPausesBefore.get(slug)) continue;
    if (snapshot.parts.get(slug)?.active === true) continue;
    const received = snapshot.parts.get(slug)?.received ?? 0;
    const total = snapshot.parts.get(slug)?.total ?? 0;
    try {
      const { id } = await mutate<DownloadStartResponse>('POST', '/downloads', { slug });
      if (generation !== boundGeneration) return;
      if (pausesBefore !== pauses || (slugPauses.get(slug) ?? 0) !== slugPausesBefore.get(slug)) {
        // Paused while the host made this job: Pause did not know it.
        await cancelDownload(id);
        if (pausesBefore !== pauses) return;
        continue;
      }
      follow(slug, id, received, total);
    } catch (error) {
      if (generation !== boundGeneration || pausesBefore !== pauses) return;
      if ((slugPauses.get(slug) ?? 0) !== slugPausesBefore.get(slug)) continue;
      put({ error: errMessage(error) });
      await adopt();
      return;
    }
  }
}

async function cancelDownload(id: string): Promise<void> {
  await mutate('DELETE', `/downloads/${encodeURIComponent(id)}`).catch(() => {});
}

/**
 * Ends the downloads; the files fetched so far stay in the cache. The last one first, so none starts in between.
 * When `slugs` is provided, pauses only those parts and leaves sibling downloads running.
 */
export async function pausePartDownloads(slugs?: readonly string[]): Promise<void> {
  if (slugs === undefined) {
    pauses++;
    const parts = new Map(snapshot.parts);
    for (const [slug, part] of parts) {
      if (part.active) parts.set(slug, { ...part, paused: true });
    }
    put({ parts, paused: true });
    const active = [...snapshot.parts.values()].filter((part) => part.active).reverse();
    for (const part of active) await cancelDownload(part.id);
    return;
  }
  const target = new Set(slugs);
  if (target.size === 0) return;
  const parts = new Map(snapshot.parts);
  for (const slug of target) {
    slugPauses.set(slug, (slugPauses.get(slug) ?? 0) + 1);
    const existing = parts.get(slug);
    if (existing !== undefined) parts.set(slug, { ...existing, paused: true });
  }
  put({ parts });
  const active = [...snapshot.parts.entries()]
    .filter(([slug, part]) => target.has(slug) && part.active)
    .map(([, part]) => part)
    .reverse();
  for (const part of active) await cancelDownload(part.id);
}

/** Whether `slug` was paused by the user (either globally or individually). */
export function isPartPaused(downloads: PartDownloads, slug: string): boolean {
  const part = downloads.parts.get(slug);
  return part !== undefined && !part.active && (part.paused === true || downloads.paused);
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  // The generation is bumped before the new client exists.
  const detach = subscribeConnection(() => queueMicrotask(reattach));
  // The device may have changed while no page looked.
  if (getConnectionGeneration() !== boundGeneration) reattach();
  return () => {
    listeners.delete(listener);
    detach();
  };
}

const getSnapshot = (): PartDownloads => snapshot;

export interface PartsProgress {
  received: number;
  total: number;
  /** A download of one of these parts runs or waits for its turn. */
  active: boolean;
  missing: string[];
}

export function partsProgress(parts: readonly ImagePart[], downloads: PartDownloads): PartsProgress {
  const out: PartsProgress = { received: 0, total: 0, active: false, missing: [] };
  for (const part of parts) {
    out.total += part.sizeBytes;
    if (part.present) {
      out.received += part.sizeBytes;
      continue;
    }
    out.missing.push(part.slug);
    const download = downloads.parts.get(part.slug);
    if (download === undefined) continue;
    if (download.active) out.active = true;
    // The host counts what it fetches; the catalog's size rounds it.
    out.received += Math.min(part.sizeBytes, download.received);
  }
  return out;
}

export function requiredParts(state: ImagesState): ImagePart[] {
  return state.parts.filter((part) => !part.optional);
}

export function optionalParts(state: ImagesState): ImagePart[] {
  return state.parts.filter((part) => part.optional === true);
}

export function partsOf(state: ImagesState, task: ImageTask): ImagePart[] {
  return state.parts.filter((part) => !part.optional && part.tasks.includes(task));
}

/** The parts each chosen model brings, in download order; a shared part counts for the first one alone. */
export function partsByModel(
  state: ImagesState,
  tasks: readonly ImageTask[],
): { task: ImageTask; parts: ImagePart[] }[] {
  const taken = new Set<string>();
  return tasks.map((task) => {
    const parts = partsOf(state, task).filter((part) => !taken.has(part.slug));
    for (const part of parts) taken.add(part.slug);
    return { task, parts };
  });
}

export function sizeOf(parts: readonly ImagePart[]): number {
  return parts.reduce((sum, part) => sum + part.sizeBytes, 0);
}

export function usePartDownloads(state: ImagesState | null): PartDownloads {
  const value = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  const slugs = state === null ? '' : state.parts.map((part) => part.slug).join('\n');
  useEffect(() => {
    if (slugs === '') return;
    partSlugs = new Set(slugs.split('\n'));
    void adopt();
  }, [slugs]);
  return value;
}
