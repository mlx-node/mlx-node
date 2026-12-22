/**
 * A list or an item of Personal on the screen. It loads when somebody shows it, loads again when its `rev` moved, and
 * keeps the old rows until the new ones are there. Loads of one resource run one after the other, so an older answer
 * never replaces a newer one.
 */

import { useRef, useSyncExternalStore } from 'react';

import { getConnectionGeneration, getTransportUp, subscribeConnection } from '../connection';
import { subscribeMinute } from './minute';
import { personalState } from './state';
import type { PersonalState } from './types';

export type Rev = keyof PersonalState['rev'];

export interface Shown<T> {
  /** Null before the first answer. */
  data: T | null;
  /** Of the last load, with the old data still there. */
  error: Error | null;
  /** Nothing to show yet, and no error. */
  isLoading: boolean;
  /** A load runs under old data or under an error. */
  isRefreshing: boolean;
  /** "Show more" of a paged list runs. */
  isLoadingMore: boolean;
}

export interface Paged<Row> {
  rows: Row[];
  hasMore: boolean;
  /** Of all pages, when the host says it. */
  total: number | null;
}

export interface Resource<T> {
  subscribe: (listener: () => void) => () => void;
  getSnapshot: () => Shown<T>;
  reload: () => void;
  /** The next page; nothing for a resource without pages. */
  loadMore: () => void;
}

/** Changes what is shown before the host has answered. It may run again on newer data, so it must allow that. */
export type Change<T> = (data: T) => T;

interface Patch<T> {
  change: Change<T>;
  /** The first load whose answer holds the write; null while the write runs. */
  heldBy: number | null;
}

export interface ResourceSpec<T> {
  /** `shown` is the data now: a paged list loads as many rows again. */
  load: (shown: T | null) => Promise<T>;
  more?: (shown: T) => Promise<T>;
  hasMore?: (shown: T) => boolean;
  revs: readonly Rev[];
  /** Two loads start at least this far apart, while there is something to show. */
  gapMs?: number;
  /**
   * The data is old although no `rev` moved. It is asked once a minute while the window is visible, and `true` loads
   * again.
   */
  isStale?: (shown: T, now: number) => boolean;
}

const LOADING: Shown<never> = {
  data: null,
  error: null,
  isLoading: true,
  isRefreshing: false,
  isLoadingMore: false,
};

function revText(revs: readonly Rev[]): string {
  const state = personalState.getSnapshot().state;
  return state === null ? '' : revs.map((rev) => state.rev[rev]).join();
}

export class LiveResource<T> implements Resource<T> {
  private readonly spec: ResourceSpec<T>;
  private readonly listeners = new Set<() => void>();
  private base: T | null = null;
  private error: Error | null = null;
  private patches: Array<Patch<T>> = [];
  private shown: Shown<T> = LOADING;
  private shownBase: T | null = null;
  private shownPatches = 0;
  /** What runs now. */
  private running: 'load' | 'more' | null = null;
  private wantsLoad = true;
  private wantsMore = false;
  /** The number of the last load that began. */
  private loads = 0;
  private startedAt = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private seenRev = '';
  private generation = getConnectionGeneration();
  /** Answers asked for before it moved are dropped. */
  private epoch = 0;
  private ends: Array<() => void> = [];

  constructor(spec: ResourceSpec<T>) {
    this.spec = spec;
  }

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    if (this.listeners.size === 1) {
      // The client of a new port is made after its listeners were called.
      this.ends = [personalState.subscribe(this.check), subscribeConnection(() => queueMicrotask(this.check))];
      if (this.spec.isStale !== undefined) this.ends.push(subscribeMinute(this.onMinute));
      this.check();
    }
    return () => {
      this.listeners.delete(listener);
      if (this.listeners.size > 0) return;
      for (const end of this.ends) end();
      this.ends = [];
      if (this.timer !== null) clearTimeout(this.timer);
      this.timer = null;
    };
  };

  readonly getSnapshot = (): Shown<T> => this.shown;

  readonly reload = (): void => {
    this.wantsLoad = true;
    this.next();
  };

  readonly loadMore = (): void => {
    if (this.base === null || this.spec.hasMore?.(this.base) !== true || this.wantsMore) return;
    this.wantsMore = true;
    this.next();
  };

  get isShown(): boolean {
    return this.listeners.size > 0;
  }

  /** Shows `change` at once. `settle(true)`: the write is done. `settle(false)`: it failed, and the old data is back. */
  patch(change: Change<T>): (isDone: boolean) => void {
    const patch: Patch<T> = { change, heldBy: null };
    this.patches.push(patch);
    this.publish();
    return (isDone) => {
      if (isDone) patch.heldBy = this.loads + 1;
      else this.patches = this.patches.filter((item) => item !== patch);
      this.reload();
    };
  }

  /** Nothing of the old data is shown again. */
  forget(): void {
    this.epoch += 1;
    this.running = null;
    this.base = null;
    this.error = null;
    this.patches = [];
    this.wantsMore = false;
    this.reload();
  }

  private readonly check = (): void => {
    if (this.generation !== getConnectionGeneration()) {
      this.generation = getConnectionGeneration();
      this.epoch += 1;
      this.running = null;
      this.wantsMore = false;
      this.wantsLoad = true;
      this.startedAt = 0;
    }
    if (revText(this.spec.revs) !== this.seenRev) this.wantsLoad = true;
    this.next();
  };

  private readonly onMinute = (): void => {
    if (this.base === null || document.visibilityState !== 'visible') return;
    if (this.spec.isStale?.(this.base, Date.now()) === true) this.reload();
  };

  private next(): void {
    if (this.running === null && this.isShown && getTransportUp()) {
      if (this.wantsLoad) this.startLoad();
      else if (this.wantsMore) void this.run('more', () => this.spec.more!(this.base!));
    }
    this.publish();
  }

  private startLoad(): void {
    // With nothing on the screen there is nothing to wait for.
    const wait = this.base === null ? 0 : this.startedAt + (this.spec.gapMs ?? 0) - Date.now();
    if (wait > 0) {
      this.timer ??= setTimeout(() => {
        this.timer = null;
        this.next();
      }, wait);
      return;
    }
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.startedAt = Date.now();
    this.seenRev = revText(this.spec.revs);
    this.wantsLoad = false;
    this.loads += 1;
    void this.run('load', () => this.spec.load(this.base));
  }

  private async run(what: 'load' | 'more', call: () => Promise<T>): Promise<void> {
    this.running = what;
    const { epoch, loads } = this;
    let failure: Error | null = null;
    let answer: T | null = null;
    try {
      answer = await call();
    } catch (error) {
      failure = error instanceof Error ? error : new Error(String(error));
    }
    if (epoch !== this.epoch) return;
    this.running = null;
    if (what === 'more') this.wantsMore = false;
    if (answer !== null) {
      this.base = answer;
      this.patches = this.patches.filter(({ heldBy }) => heldBy === null || heldBy > loads);
    }
    this.error = failure;
    this.next();
  }

  private publish(): void {
    const { base, error, running } = this;
    const data = base === null ? null : this.patches.reduce<T>((shown, { change }) => change(shown), base);
    const next: Shown<T> = {
      data,
      error,
      isLoading: data === null && error === null,
      isRefreshing: running === 'load' && (data !== null || error !== null),
      isLoadingMore: this.wantsMore,
    };
    const isSame =
      this.patches.length === 0 && this.shownPatches === 0 && this.shownBase === base
        ? (Object.keys(next) as Array<keyof Shown<T>>).every((key) => next[key] === this.shown[key])
        : false;
    this.shownBase = base;
    this.shownPatches = this.patches.length;
    if (isSame) return;
    this.shown = next;
    for (const listener of this.listeners) listener();
  }
}

// ---- One for each key --------------------------------------------------------------------------------------------

const KEPT = 24;
const families: Array<Family<never, never>> = [];

/** The resources of one route, by what they were asked with. The newest that nobody shows stay for a quick way back. */
export class Family<Key, T> {
  private readonly make: (key: Key) => LiveResource<T>;
  private readonly held = new Map<string, { key: Key; item: LiveResource<T> }>();

  constructor(make: (key: Key) => LiveResource<T>) {
    this.make = make;
    families.push(this as unknown as Family<never, never>);
  }

  of(key: Key): LiveResource<T> {
    const name = JSON.stringify(key);
    const known = this.held.get(name);
    if (known !== undefined) return known.item;
    const made = this.make(key);
    this.held.set(name, { key, item: made });
    if (this.held.size > KEPT) {
      const old = [...this.held].find(([, { item }]) => !item.isShown && item !== made);
      if (old !== undefined) this.held.delete(old[0]);
    }
    return made;
  }

  /** The data of each resource that has some. */
  known(): T[] {
    return [...this.held.values()].map(({ item }) => item.getSnapshot().data).filter((data) => data !== null);
  }

  /** Every resource of the family, for a write that more than one of them shows. `key`: what it was asked with. */
  patch(change: (data: T, key: Key) => T): (isDone: boolean) => void {
    const settles = [...this.held.values()].map(({ key, item }) => item.patch((data) => change(data, key)));
    return (isDone) => {
      for (const settle of settles) settle(isDone);
    };
  }

  forget(): void {
    for (const { item } of this.held.values()) item.forget();
  }
}

const others: Array<() => void> = [];

/** `forget` runs after a reset too: for what a page keeps beside these lists. */
export function onForget(forget: () => void): void {
  others.push(forget);
}

/** After a reset nothing that was deleted may show again. */
export function forgetShown(): void {
  for (const family of families) family.forget();
  for (const forget of others) forget();
}

// ---- Pages -------------------------------------------------------------------------------------------------------

export interface PageSpec<Row, Cursor> {
  page: (before: Cursor | null) => Promise<Paged<Row>>;
  id: (row: Row) => string | number;
  /** What `before` takes to go on after this row. */
  cursor: (row: Row) => Cursor;
  revs: readonly Rev[];
}

/** A row that a new one pushed to the next page comes twice; the first one stays. */
function joined<Row>(rows: Row[], next: readonly Row[], id: (row: Row) => string | number): Row[] {
  const seen = new Set(rows.map(id));
  return [...rows, ...next.filter((row) => !seen.has(id(row)))];
}

/** A list with "Show more". A new load reads as far down as the list was open, and shows all of it at once. */
export function pagedResource<Row, Cursor>({
  page,
  id,
  cursor,
  revs,
}: PageSpec<Row, Cursor>): LiveResource<Paged<Row>> {
  const next = async (shown: Paged<Row>): Promise<Paged<Row>> => {
    const last = shown.rows.at(-1);
    if (last === undefined) return shown;
    const more = await page(cursor(last));
    const rows = joined(shown.rows, more.rows, id);
    // A page that brings nothing new would be asked for again and again.
    return { rows, hasMore: more.hasMore && rows.length > shown.rows.length, total: more.total };
  };
  return new LiveResource<Paged<Row>>({
    revs,
    hasMore: (shown) => shown.hasMore,
    more: next,
    load: async (shown) => {
      let list = await page(null);
      if (shown === null || shown.rows.length <= list.rows.length) return list;
      const last = id(shown.rows.at(-1)!);
      const enough = shown.rows.length + list.rows.length;
      while (list.hasMore && list.rows.length < enough && !list.rows.some((row) => id(row) === last)) {
        list = await next(list);
      }
      return list;
    },
  });
}

// ---- In a component ----------------------------------------------------------------------------------------------

const subscribeNothing = (): (() => void) => () => {};
const IDLE: Shown<never> = { ...LOADING, isLoading: false };
const NOTHING: Resource<never> = {
  subscribe: subscribeNothing,
  getSnapshot: () => IDLE,
  reload: () => {},
  loadMore: () => {},
};

export type Live<T> = Shown<T> & Pick<Resource<T>, 'reload' | 'loadMore'>;

/** Null shows nothing and loads nothing. */
export function useResource<T>(resource: Resource<T> | null): Live<T> {
  const { subscribe, getSnapshot, reload, loadMore } = resource ?? (NOTHING as Resource<T>);
  return { ...useSyncExternalStore(subscribe, getSnapshot, getSnapshot), reload, loadMore };
}

/** As {@link useResource}, for a filter or a search: the rows of the last one stay until the new ones are there. */
export function useFiltered<T>(resource: Resource<T> | null): Live<T> {
  const live = useResource(resource);
  const last = useRef<T | null>(null);
  if (resource === null || live.error !== null) last.current = null;
  else if (live.data !== null) last.current = live.data;
  if (!live.isLoading || last.current === null) return live;
  return { ...live, data: last.current, isLoading: false, isRefreshing: true };
}
