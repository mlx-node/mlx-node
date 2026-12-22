/**
 * What this page did to the views of one conversation that the host has not answered yet (docs/intelligent-ui.md
 * 10.1, 12.3): the local echo of bound controls, `{ value, n }` per fence key and state name, and why the last action
 * on a fence failed. An echo goes when the host's `live.echo[client]` reaches its `n`, or after 5 s.
 */

import type { UiEvent, UiInput, UiValue } from '@mlx-node/genui/types';

import type { ComposerPhase } from '../components/arc-x/composer/send-button';
import type { UiEntries, UiFenceRef, UiFenceState } from './ui-store';

/** An echo the host did not confirm goes after this time. */
export const ECHO_LIFE_MS = 5_000;

/** The deepest level a view draws (`UiKids` in `components/arc-x/gen-ui/parts.tsx`). */
const MAX_DEPTH = 64;

/** A fence as this page changed it: the values it set and the host did not confirm, and the last failure. */
export interface UiFenceLocal {
  values: Readonly<Record<string, UiValue>> | null;
  problem: string | null;
}

export interface UiEcho {
  /** This page's name in `live.echo`. */
  readonly client: string;
  /** A bound control moved: the value shows at once; the host gets at most one input a frame, and the last one. */
  input(ref: UiFenceRef, name: string, value: UiValue): void;
  /** The host's trees changed: the echoes they confirm go. */
  confirm(ui: UiEntries): void;
  /**
   * A Button, an Option or Fix on a fence: `send` runs once the host took every input of that fence this page sent
   * and a tree that shows them is in (`confirm`), so the message is built from the values the person saw, with the
   * fence's key and the node's `send` text from that tree (a Fix has its own words: undefined). An echo no tree
   * confirms ends with its life, and the action goes on with the tree then. It does not run after a refused input
   * (the value rolls back), when the fence is gone, or when that tree does not draw the Button or Option, disables it
   * or gives it no `send`.
   */
  action(event: UiEvent, send: (event: UiEvent, text: string | undefined) => void): void;
  /** An action on a fence failed, or (null) went through. */
  problem(ref: UiFenceRef, message: string | null): void;
  /** One fence's local state; the same object until it changes. */
  local(key: string): UiFenceLocal;
  subscribe(listener: () => void): () => void;
  close(): void;
}

interface Echo {
  entry: number;
  fence: string;
  name: string;
  value: UiValue;
  /** The input that carried it; null while it waits for the next frame. */
  n: number | null;
}

export interface UiEchoOptions {
  post(input: UiInput): Promise<unknown>;
  /** The sentence a failed post shows on its fence. */
  message(error: unknown): string;
  /** Waits for the next animation frame. */
  frame?: () => Promise<void>;
  client?: string;
}

const NONE: UiFenceLocal = { values: null, problem: null };

interface Held {
  event: UiEvent;
  send: (event: UiEvent, text: string | undefined) => void;
  refused: boolean;
}

/** The node draws: a root reaches it through no hidden node, less than 64 levels deep (`UiFenceState.shows` on the phone). */
function shows(fence: UiFenceState, id: string): boolean {
  const seen = new Set<string>();
  const holds = (at: string, depth: number): boolean => {
    const node = fence.nodes.get(at);
    if (depth >= MAX_DEPTH || node === undefined || node.hidden === true || seen.has(at)) return false;
    seen.add(at);
    return at === id || (node.kids ?? []).some((kid) => holds(kid, depth + 1));
  };
  return fence.meta.roots.some((root) => holds(root, 0));
}

/**
 * Whether a press can go with this tree (`UiFenceState.allows` on the phone): Fix while the inline view did not draw
 * (`lookOf` in gen-ui-block.tsx); a Button or an Option that is drawn on a settled view, not disabled by the engine
 * (`disabled: true`, docs/intelligent-ui.md 5), with a `send`.
 */
function allows(fence: UiFenceState, event: UiEvent): boolean {
  const { kind, status } = fence.meta;
  if (event.kind === 'fix') return kind === 'inline' && (status === 'broken' || status === 'failed');
  const node = fence.nodes.get(event.node);
  if (status !== 'settled' || node === undefined || !shows(fence, event.node)) return false;
  const text = node.props.send;
  return node.props.disabled !== true && typeof text === 'string' && text !== '';
}

function nextFrame(): Promise<void> {
  return new Promise((resolve) => {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => resolve());
    else setTimeout(resolve, 16);
  });
}

function echoKey(fence: string, name: string): string {
  return `${fence}\n${name}`;
}

export function createUiEcho(options: UiEchoOptions): UiEcho {
  const client = options.client ?? globalThis.crypto.randomUUID();
  const frame = options.frame ?? nextFrame;
  const echoes = new Map<string, Echo>();
  const waiting = new Map<string, { ref: UiFenceRef; name: string; value: UiValue }>();
  const problems = new Map<string, string>();
  const locals = new Map<string, UiFenceLocal>();
  const listeners = new Set<() => void>();
  const timers = new Set<ReturnType<typeof setTimeout>>();
  let sent = 0;
  let pumping = false;
  let closed = false;
  /** The input being posted. */
  let flight: UiFenceRef | null = null;
  const held: Held[] = [];
  let latest: UiEntries | null = null;

  const onFence = (ref: UiFenceRef, event: UiEvent): boolean =>
    ref.entry === event.entry && ref.ordinal === event.ordinal;

  const busy = (event: UiEvent): boolean => {
    if (flight !== null && onFence(flight, event)) return true;
    for (const item of waiting.values()) if (onFence(item.ref, event)) return true;
    for (const echo of echoes.values()) if (echo.entry === event.entry && echo.fence === event.key) return true;
    return false;
  };

  const fenceNow = (event: UiEvent) => latest?.get(event.entry)?.fences.find((fence) => fence.f === event.ordinal);

  /** Sends by the tree as the page has it: a Button or an Option that tree does not let a person press is dropped. */
  const run = (item: Held): void => {
    const fence = fenceNow(item.event);
    if (item.refused || fence === undefined || !allows(fence, item.event)) return;
    const key = fence.meta.key;
    const text = fence.nodes.get(item.event.node)?.props.send;
    item.send(
      key === undefined || key === item.event.key ? item.event : { ...item.event, key },
      item.event.kind === 'send' && typeof text === 'string' ? text : undefined,
    );
  };

  const release = (): void => {
    if (held.length === 0) return;
    const ready: Held[] = [];
    const still: Held[] = [];
    for (const item of held) (busy(item.event) ? still : ready).push(item);
    held.splice(0, held.length, ...still);
    for (const item of ready) run(item);
  };

  const changed = (fence: string): void => {
    locals.delete(fence);
    for (const listener of Array.from(listeners)) listener();
  };

  const expire = (key: string, n: number): void => {
    const echo = echoes.get(key);
    if (echo === undefined || echo.n !== n || waiting.has(key)) return;
    echoes.delete(key);
    changed(echo.fence);
    release();
  };

  const pump = async (): Promise<void> => {
    pumping = true;
    while (!closed) {
      const first = waiting.entries().next();
      if (first.done === true) break;
      const [key, item] = first.value;
      waiting.delete(key);
      sent += 1;
      const n = sent;
      const echo = echoes.get(key);
      if (echo !== undefined) echo.n = n;
      const timer = setTimeout(() => {
        timers.delete(timer);
        expire(key, n);
      }, ECHO_LIFE_MS);
      timers.add(timer);
      const input: UiInput = {
        entry: item.ref.entry,
        ordinal: item.ref.ordinal,
        key: item.ref.key,
        name: item.name,
        value: item.value,
        client,
        n,
      };
      flight = item.ref;
      try {
        await options.post(input);
        if (problems.delete(item.ref.key)) changed(item.ref.key);
      } catch (error) {
        for (const hold of held) if (onFence(item.ref, hold.event)) hold.refused = true;
        if (!closed) {
          if (echoes.get(key)?.n === n && !waiting.has(key)) echoes.delete(key);
          problems.set(item.ref.key, options.message(error));
          changed(item.ref.key);
        }
      }
      flight = null;
      if (closed) break;
      release();
      await frame();
    }
    pumping = false;
  };

  return {
    client,
    input(ref, name, value) {
      if (closed) return;
      const key = echoKey(ref.key, name);
      echoes.set(key, { entry: ref.entry, fence: ref.key, name, value, n: echoes.get(key)?.n ?? null });
      waiting.set(key, { ref, name, value });
      changed(ref.key);
      if (!pumping) void pump();
    },
    confirm(ui) {
      latest = ui;
      const gone = new Set<string>();
      for (const [key, echo] of echoes) {
        if (echo.n === null || waiting.has(key)) continue;
        const fence = ui.get(echo.entry)?.fences.find((x) => x.meta.key === echo.fence);
        const applied = fence?.live?.echo?.[client];
        if (applied === undefined || applied < echo.n) continue;
        echoes.delete(key);
        gone.add(echo.fence);
      }
      for (const fence of gone) changed(fence);
      release();
    },
    action(event, send) {
      if (closed) return;
      const item: Held = { event, send, refused: false };
      if (busy(event)) held.push(item);
      else run(item);
    },
    problem(ref, message) {
      if (message === null ? !problems.delete(ref.key) : problems.get(ref.key) === message) return;
      if (message !== null) problems.set(ref.key, message);
      changed(ref.key);
    },
    local(fence) {
      const cached = locals.get(fence);
      if (cached !== undefined) return cached;
      let values: Record<string, UiValue> | null = null;
      for (const echo of echoes.values()) {
        if (echo.fence !== fence) continue;
        values ??= {};
        values[echo.name] = echo.value;
      }
      const problem = problems.get(fence) ?? null;
      const local = values === null && problem === null ? NONE : { values, problem };
      locals.set(fence, local);
      return local;
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    close() {
      closed = true;
      held.length = 0;
      for (const timer of timers) clearTimeout(timer);
      timers.clear();
      listeners.clear();
    },
  };
}

/**
 * Where a press on a view goes in a composer phase, as Enter goes: sent when nothing runs, queued while an answer
 * starts or runs or an op runs; refused while an answer stops or this window starts one, where Enter does nothing.
 */
export function pressRoute(phase: ComposerPhase): 'send' | 'queue' | 'refuse' {
  if (phase === 'idle') return 'send';
  return phase === 'starting' || phase === 'running' || phase === 'op' ? 'queue' : 'refuse';
}
