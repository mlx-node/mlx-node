// Served in place of the app's `lib/live.ts` in the Control Panel frame: the same exports, fed by a replay instead of
// the runtime's event stream. The replay is `liveFeed` of src/data/control-panel.json (scripts/make-control-panel-mock.ts
// says how it is made): one snapshot a second from the picture's clock on, in a loop of answers that has no seam. Each
// second the store hands the next snapshot to the app's own `recordLiveSnapshot`, moves the clock the app's modules
// read (clock.ts), and tells its readers, as `lib/live.ts` does for a `runtime` event. An answer that ends counts as a
// `data` event: the turn list gets its row (use-api.mock.ts).
// At rest (before `watchFeed`, with reduced motion, off screen, in a hidden page) the store holds one snapshot and no
// timer runs.
import { recordLiveSnapshot, resetLiveHistory } from '@dashboard/lib/live-history';
import type { AppUpdateState, RemoteState, RuntimeLive, TurnRow } from '@dashboard/lib/types';
import { useSyncExternalStore } from 'react';

import { cp } from './answers';
import { setClockAhead } from './clock';

type LiveTurn = RuntimeLive['processes'][number]['turns'][number];

const base = cp.live as unknown as RuntimeLive;
const feed = cp.liveFeed;
const rows = feed.rows as unknown as TurnRow[];
const SECOND = 1000;
const LOOP_MS = feed.seconds * SECOND;
/**
 * The replay stops after this many loops, on its first frame (the picture at rest). 20 loops are 26 minutes: the clock
 * stays inside the hour the hourly and per-minute answers were made for.
 */
const LOOPS = 20;
const LAST_SECOND = LOOPS * feed.seconds;

/** An id of the first loop as the id of a later one: the same answer again is a new call. */
function inLoop(id: string, loop: number): string {
  if (loop === 0) return id;
  const tail = loop.toString(16).padStart(4, '0');
  return `${id.slice(0, id.length - tail.length)}${tail}`;
}

/** Session 0 of a loop is the conversation the loop before started (the frozen snapshot's, for the first loop). */
function sessionIn(session: number, loop: number): string {
  const started = loop - 1 + session;
  return started < 0 ? feed.sessions[0]! : inLoop(feed.sessions[1]!, started);
}

function snapshotAt(second: number): RuntimeLive {
  if (second === 0) return base;
  const loop = Math.floor(second / feed.seconds);
  const frame = feed.frames[second % feed.seconds]!;
  const ahead = second * SECOND;
  const process = base.processes[0]!;
  const shape = process.turns[0]!;
  const turns = frame.turns.map((shown): LiveTurn => {
    const turn = feed.turns[shown.turn]!;
    const at = loop + shown.loop;
    return {
      ...shape,
      traceId: inLoop(turn.traceId, at),
      startedAt: turn.startedAt + at * LOOP_MS,
      dispatch: turn.dispatch as LiveTurn['dispatch'],
      phase: shown.phase as LiveTurn['phase'],
      prepareMs: shown.prepareMs,
      prefillElapsedMs: shown.prefillElapsedMs,
      decodeElapsedMs: shown.decodeElapsedMs,
      promptTokens: turn.promptTokens,
      cachedTokens: turn.cachedTokens,
      prefillTotal: turn.promptTokens - turn.cachedTokens,
      prefillDone: shown.prefillDone,
      generatedTokens: shown.generatedTokens,
      clientSession: sessionIn(turn.session, at),
    };
  });
  const work = process.work.ms;
  return {
    ...base,
    now: base.now + ahead,
    supervisor: base.supervisor === null ? null : { ...base.supervisor, writtenAt: base.supervisor.writtenAt + ahead },
    processes: [
      {
        ...process,
        ts: process.ts + ahead,
        work: {
          ms: {
            ...work,
            prepare: work.prepare + loop * feed.loop.work.prepare + frame.work.prepare,
            prefill: work.prefill + loop * feed.loop.work.prefill + frame.work.prefill,
            decode: work.decode + loop * feed.loop.work.decode + frame.work.decode,
          },
        },
        rates: { ...process.rates, outputTps: frame.outputTps },
        counters: {
          ...process.counters,
          ok: process.counters.ok + loop * feed.loop.ok + frame.ok,
          outputTokens: process.counters.outputTokens + loop * feed.loop.outputTokens + frame.outputTokens,
        },
        models: process.models.map((model, index) => (index === 0 ? { ...model, inFlight: turns.length } : model)),
        turns,
      },
    ],
  };
}

let second = 0;
let snapshot = base;
let ended = 0;
let timer: ReturnType<typeof setInterval> | undefined;
const listeners = new Set<() => void>();

function tick(): void {
  if (second >= LAST_SECOND) {
    play(false);
    return;
  }
  second += 1;
  setClockAhead(second * SECOND);
  snapshot = snapshotAt(second);
  ended = Math.floor(second / feed.seconds) * feed.loop.ok + feed.frames[second % feed.seconds]!.ok;
  recordLiveSnapshot(snapshot);
  for (const listener of listeners) listener();
}

function play(on: boolean): void {
  if (on === (timer !== undefined)) return;
  if (on) timer = setInterval(tick, SECOND);
  else {
    clearInterval(timer);
    timer = undefined;
  }
}

/**
 * Runs the replay while the frame is on screen in a visible page, and stops it when it is not. Not called under
 * reduced motion. In a frame, an observer with no root reports against the top page's viewport.
 */
export function watchFeed(): () => void {
  let onScreen = typeof IntersectionObserver === 'undefined';
  const sync = (): void => play(onScreen && document.visibilityState === 'visible');
  const observer =
    typeof IntersectionObserver === 'undefined'
      ? null
      : new IntersectionObserver((entries) => {
          onScreen = entries.at(-1)?.isIntersecting ?? onScreen;
          sync();
        });
  observer?.observe(document.documentElement);
  document.addEventListener('visibilitychange', sync);
  sync();
  return () => {
    observer?.disconnect();
    document.removeEventListener('visibilitychange', sync);
    play(false);
  };
}

/** The newest answers the replay has ended, newest first: rows of the app's turn list. */
export function endedRows(limit: number): TurnRow[] {
  const out: TurnRow[] = [];
  let loop = Math.floor(second / feed.seconds);
  let count = feed.frames[second % feed.seconds]!.ok;
  while (out.length < limit && loop >= 0) {
    for (let turn = count - 1; turn >= 0 && out.length < limit; turn -= 1) {
      const row = rows[turn]!;
      out.push(loop === 0 ? row : { ...row, traceId: inLoop(row.traceId, loop), ts: row.ts + loop * LOOP_MS });
    }
    loop -= 1;
    count = rows.length;
  }
  return out;
}

let seeded = false;
/** The two minutes before the snapshot, for the Engine card's activity strip. */
export function seedLiveHistory(): void {
  if (seeded) return;
  seeded = true;
  resetLiveHistory();
  for (const sample of cp.liveHistory) {
    const process = base.processes[0]!;
    recordLiveSnapshot({
      ...base,
      now: sample.t,
      processes: [
        {
          ...process,
          ts: sample.t,
          work: { ms: sample.work },
          rates: { ...process.rates, outputTps: sample.outputTps },
          models: process.models.map((model, index) => ({ ...model, inFlight: index === 0 ? sample.inFlight : 0 })),
          turns: sample.t === base.now ? process.turns : [],
        },
      ],
    });
  }
}

export function subscribeLiveStore(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
export function getRuntimeLive(): RuntimeLive | undefined {
  return snapshot;
}
/** The answers ended so far: it changes when the app would get a `data` event. */
export function getDataVersion(): number {
  return ended;
}
export function useRuntimeLive(): RuntimeLive | undefined {
  return useSyncExternalStore(subscribeLiveStore, getRuntimeLive, getRuntimeLive);
}
export function useDataVersion(): number {
  return useSyncExternalStore(subscribeLiveStore, getDataVersion, getDataVersion);
}

/** The site's app is always up to date: no update card, toast or Settings row. */
export function getAppUpdate(): AppUpdateState | undefined {
  return undefined;
}

export function useAppUpdate(): AppUpdateState | undefined {
  return undefined;
}

/** The site's embedded Control Panel mock has no Remote Access backend. */
export function getRemoteLive(): RemoteState | null {
  return null;
}

export function useRemoteLive(): RemoteState | null {
  return null;
}

export function setRemoteLiveListener(_listener: ((state: RemoteState | null) => void) | null): void {
  // No remote live feed in the static website mock.
}
