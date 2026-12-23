import { useCallback, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';

import { partList, useThreadParts } from '../../../lib/personal/lists';
import { onForget, type Shown } from '../../../lib/personal/resource';
import type { ThreadPart, ThreadPartBody } from '../../../lib/personal/types';
import type { TurnMetric } from '../../../lib/types';
import { getDraftHostScope } from '../../chat/drafts';
import { useConversation } from '../../chat/use-conversation';
import { aboutOf, type OpenPart } from './rows';
import { keptSubjects } from './sending';

/** The page opens older parts by itself until it has this many entries and messages. */
export const FIRST_ROWS = 20;
/** It opens at most this many. */
export const FIRST_PARTS = 3;
/** With more open entries and messages than this the next visit begins with the first parts again. */
const KEPT_ROWS = 300;

type Conversation = ReturnType<typeof useConversation>;
type Body = Shown<ThreadPartBody>;

export interface ShownPart extends OpenPart {
  turns: TurnMetric[];
  about: ReadonlyMap<number, string>;
  /** The transcript of this part could not be read whole. */
  transcriptError: string | null;
  isLive: boolean;
}

export interface Earlier {
  /** There is an older part that is not open. */
  hasMore: boolean;
  isLoading: boolean;
  error: Error | null;
  /** Opens the next older part once it is loaded; after a failure it asks again. */
  open: () => void;
  /** Opens every part down to this one, or to the one that has this moment, one after the other. */
  openTo: (place: string | number) => void;
  /** Opens no more parts than there are. */
  stop: () => void;
  /** Why the last {@link openTo} did not get there. */
  openError: Error | null;
  /** The part of the last {@link openTo} is not there any more. */
  isGone: boolean;
}

export interface ThreadParts {
  /** Oldest first. */
  parts: ShownPart[];
  /** The name of the scroll place that goes with these parts. */
  place: string;
  /** The first parts are not there yet. */
  isLoading: boolean;
  /** Why there is nothing to show. */
  error: Error | null;
  reload: () => void;
  earlier: Earlier;
  conversation: Conversation;
}

interface Visit {
  /** Null: the first parts. */
  oldest: string | null;
  place: string;
}

const FIRST_VISIT: Visit = { oldest: null, place: 'personal' };
/** The open parts of the last visit, for the way back to this tab. */
let kept: (Visit & { scope: string }) | null = null;

onForget(() => {
  kept = null;
});

/** The bodies of several parts at once, in the order of `ids`. */
function useBodies(ids: readonly string[]): readonly Body[] {
  const key = ids.join(' ');
  const last = useRef<readonly Body[]>([]);
  const wanted = useRef(ids);
  wanted.current = ids;
  const subscribe = useCallback(
    (listener: () => void) => {
      const ends = wanted.current.map((id) => partList.of(id).subscribe(listener));
      return () => {
        for (const end of ends) end();
      };
    },
    // The ids by their words: a new array with the same ones is the same subscription.
    [key],
  );
  return useSyncExternalStore(subscribe, () => {
    const next = wanted.current.map((id) => partList.of(id).getSnapshot());
    if (next.length !== last.current.length || next.some((body, i) => body !== last.current[i])) last.current = next;
    return last.current;
  });
}

const linesOf = (body: ThreadPartBody | null): number =>
  body === null ? 0 : body.entries.length + body.messages.length;

/** How many of the newest parts are open: down to `oldest`, else until there is enough to read. */
function openCount(rows: readonly ThreadPart[], oldest: string | null): { count: number; isEnough: boolean } {
  const at = rows.findIndex(({ sessionId }) => sessionId === oldest);
  if (at !== -1) return { count: at + 1, isEnough: true };
  let lines = 0;
  for (const [index, { sessionId }] of rows.entries()) {
    const { data, error } = partList.of(sessionId).getSnapshot();
    // One that does not load holds nothing back; it says so in its place.
    if (data === null && error === null) return { count: index + 1, isEnough: false };
    lines += linesOf(data);
    if (lines >= FIRST_ROWS || index + 1 === FIRST_PARTS) return { count: index + 1, isEnough: true };
  }
  return { count: rows.length, isEnough: true };
}

/** A session by its id, or a moment. */
type Wish = 'next' | (string & {}) | number;

/** Where the part is that the user waits for; -1 while the list does not have it. The oldest part holds all before it. */
function placeOf(wish: Wish, rows: readonly ThreadPart[], count: number, isAll: boolean): number {
  if (wish === 'next') return count;
  if (typeof wish === 'string') return rows.findIndex(({ sessionId }) => sessionId === wish);
  const at = rows.findIndex(({ startedAt }) => startedAt <= wish);
  return at === -1 && isAll ? rows.length - 1 : at;
}

/** The open parts of the thread. `liveId`: the session that takes the next message, whose words come by its stream. */
export function useThreadOpen(liveId: string | null): ThreadParts {
  const list = useThreadParts();
  // Personal draws no views (docs/personal-agent.md).
  const conversation = useConversation(liveId, { views: false });
  const rows = useMemo(() => list.data?.rows ?? [], [list.data]);
  const [visit] = useState<Visit>(() => (kept?.scope === getDraftHostScope() ? kept : FIRST_VISIT));
  const [oldest, setOldest] = useState(visit.oldest);
  const [asked, setAsked] = useState<{ wish: Wish; before: ReadonlySet<Error> } | null>(null);
  const [isGone, setIsGone] = useState(false);

  // It reads the bodies as they are now, so each one that comes can ask for one more.
  const { count, isEnough } = openCount(rows, oldest);
  const wish = asked?.wish ?? null;
  const isAll = list.data?.hasMore === false;
  const wishAt = wish === null ? -1 : placeOf(wish, rows, count, isAll);
  const isWishKnown = wishAt >= 0 && wishAt < rows.length;
  const loaded = rows.slice(0, Math.max(count, isWishKnown ? wishAt + 1 : 0));
  const bodies = useBodies(loaded.map(({ sessionId }) => sessionId));

  const isFirst = list.data === null || !isEnough;
  /** The page had its first parts. A first message then brings a part that loads under it: the page does not go away. */
  const wasReady = useRef(false);
  wasReady.current = list.data !== null && (isEnough || wasReady.current);
  const last = rows[count - 1]?.sessionId ?? null;
  const isKept =
    count <= FIRST_PARTS || bodies.slice(0, count).reduce((sum, { data }) => sum + linesOf(data), 0) <= KEPT_ROWS;
  useLayoutEffect(() => {
    if (isFirst || last === null) return;
    setOldest(last);
    // Many parts would come back at once, and the place means nothing without them.
    const next = isKept ? { oldest: last, place: visit.place } : { oldest: null, place: `personal ${Date.now()}` };
    kept = { scope: getDraftHostScope(), ...next };
  }, [isFirst, last, isKept, visit]);

  const { loadMore, reload, isLoadingMore, error: listError } = list;
  /** A failure from before the wish is not its own: what failed is asked for again with it. */
  const since = (error: Error | null): Error | null => (error === null || asked?.before.has(error) ? null : error);
  const hasRows = list.data?.hasMore === true;
  const waited = wish === null ? [] : bodies.slice(count);
  const wishError =
    wish === null
      ? null
      : since(waited.find(({ data, error }) => data === null && since(error) !== null)?.error ?? listError);
  const isWishReady = isWishKnown && waited.every(({ data }) => data !== null);
  useLayoutEffect(() => {
    if (wish === null || isFirst) return;
    if (isWishReady && wish !== 'next' && wishAt >= count) {
      // One part at a time: many at once would stop the whole window.
      const timer = setTimeout(() => setOldest(rows[count]!.sessionId), 0);
      return () => clearTimeout(timer);
    }
    if (isWishReady) {
      setOldest(rows[Math.max(wishAt, count - 1)]!.sessionId);
      setAsked(null);
    } else if (!isWishKnown) {
      // After a failure the user asks again, not this effect.
      if (wishError !== null) return;
      if (hasRows) loadMore();
      else {
        setIsGone(wish !== 'next');
        setAsked(null);
      }
    }
  }, [wish, isFirst, isWishReady, isWishKnown, hasRows, loadMore, rows, wishAt, count, isLoadingMore, wishError]);

  // What the stream brought of a session stays until its files have as much: the page never goes back in time.
  const streamed = useRef(new Map<string, Pick<ShownPart, 'entries' | 'turns'>>());
  const { state } = conversation;
  if (state !== null) streamed.current.set(state.conversation.id, { entries: state.entries, turns: state.turns });

  const known = useRef(new Map<string, { from: readonly unknown[]; part: ShownPart }>());
  const shown = (id: string, part: ThreadPart | null, body: ThreadPartBody | null): ShownPart => {
    const isLive = id === liveId;
    const stream = streamed.current.get(id);
    const isStream = stream !== undefined && (isLive || stream.entries.length > (body?.entries.length ?? 0));
    const { entries, turns } = isStream ? stream : (body ?? NOTHING);
    const kept = keptSubjects(id);
    const from = [part, body, entries, turns, isLive, kept];
    const old = known.current.get(id);
    if (old !== undefined && from.every((value, i) => value === old.from[i])) return old.part;
    const next: ShownPart = {
      id,
      part,
      entries,
      turns,
      messages: body?.messages ?? NOTHING.messages,
      about: sameLines(old?.part.about, aboutOf(entries, { ...kept, ...body?.about })),
      transcriptError: isStream ? (state?.transcriptError ?? null) : (body?.transcriptError ?? null),
      isLive,
    };
    known.current.set(id, { from, part: next });
    return next;
  };
  const parts = rows
    .slice(0, count)
    .map((part, index) => shown(part.sessionId, part, bodies[index]?.data ?? null))
    .reverse();
  // The state names a new session before the list has it.
  const isListed = liveId === null || rows.some(({ sessionId }) => sessionId === liveId);
  if (!isListed && state?.conversation.id === liveId) parts.push(shown(liveId, null, null));

  const failed = bodies.find(({ data, error }, index) => index < count && data === null && error !== null);
  const retry = (): Set<Error> => {
    const before = new Set<Error>();
    for (const { sessionId } of loaded) {
      const item = partList.of(sessionId);
      const { data, error } = item.getSnapshot();
      if (data !== null || error === null) continue;
      before.add(error);
      item.reload();
    }
    if (listError !== null) {
      before.add(listError);
      reload();
    }
    return before;
  };
  const again = useRef(retry);
  again.current = retry;
  const ask = useCallback((next: Wish) => {
    setIsGone(false);
    setAsked({ wish: next, before: again.current() });
  }, []);
  const stop = useCallback(() => setAsked(null), []);
  const hasFailed = wishError !== null || failed !== undefined;
  return {
    parts,
    place: visit.place,
    isLoading: isFirst && !wasReady.current && listError === null,
    error: list.data === null ? listError : null,
    reload,
    earlier: {
      hasMore: !isFirst && (count < rows.length || hasRows),
      isLoading:
        failed?.isRefreshing === true ||
        (wish !== null && (wishError === null || list.isRefreshing || waited.some((body) => body.isRefreshing))),
      error: wishError ?? failed?.error ?? null,
      open: () => (hasFailed ? void retry() : ask('next')),
      openTo: ask,
      stop,
      openError: wishError,
      isGone,
    },
    conversation,
  };
}

/** The old lines while they say the same: with new ones every message of the user is drawn again at each word. */
function sameLines(
  old: ReadonlyMap<number, string> | undefined,
  next: ReadonlyMap<number, string>,
): ReadonlyMap<number, string> {
  return old?.size === next.size && [...next].every(([index, words]) => old.get(index) === words) ? old : next;
}

const NOTHING: Pick<ThreadPartBody, 'entries' | 'turns' | 'messages'> = { entries: [], turns: [], messages: [] };
