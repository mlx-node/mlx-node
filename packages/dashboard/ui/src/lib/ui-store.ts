/**
 * The generated UI's trees as the page holds them, by entry (docs/intelligent-ui.md 9.3, 9.4). Copy on write: an
 * untouched entry, fence or node keeps its object, so memoized rows skip their render.
 */

import type { UiEntry, UiFenceMeta, UiLive, UiNode, UiOp } from '@mlx-node/genui/types';

export interface UiFenceState {
  f: number;
  meta: UiFenceMeta;
  nodes: ReadonlyMap<string, UiNode>;
  live?: UiLive;
}

export interface UiEntryState {
  fences: readonly UiFenceState[];
}

export type UiEntries = ReadonlyMap<number, UiEntryState>;

/** One fence, by the key the page holds: what `…/ui/input` and `…/ui/pass` name. */
export interface UiFenceRef {
  entry: number;
  ordinal: number;
  key: string;
}

const EMPTY: UiEntries = new Map();

/**
 * Fences that took an op they could not apply, per state: they stay out until the next `sync` (9.4). Kept beside
 * the map so the state stays a plain `ReadonlyMap`.
 */
const lostOf = new WeakMap<UiEntries, ReadonlySet<string>>();

function place(e: number, f: number): string {
  return `${e}:${f}`;
}

/** The entry and the ordinal of a {@link place}. */
function placeOf(at: string): [number, number] {
  const colon = at.indexOf(':');
  return [Number(at.slice(0, colon)), Number(at.slice(colon + 1))];
}

/** Every root and every kid names a node of the fence. */
function isWhole(meta: UiFenceMeta, nodes: ReadonlyMap<string, UiNode>): boolean {
  for (const id of meta.roots) if (!nodes.has(id)) return false;
  for (const node of nodes.values()) for (const id of node.kids ?? []) if (!nodes.has(id)) return false;
  return true;
}

/** The `ui` field of a `sync`; an absent field gives no trees. A fence whose ids do not resolve is left out. */
export function uiFromSnapshot(snapshot: readonly UiEntry[] | undefined): UiEntries {
  if (snapshot === undefined || snapshot.length === 0) return EMPTY;
  const entries = new Map<number, UiEntryState>();
  for (const entry of snapshot) {
    const fences: UiFenceState[] = [];
    for (const fence of entry.fences) {
      const nodes = new Map<string, UiNode>();
      for (const node of fence.nodes) nodes.set(node.id, node);
      if (!isWhole(fence.meta, nodes)) continue;
      fences.push(fence.live === undefined ? { f: fence.f, meta: fence.meta, nodes } : { ...fence, nodes });
    }
    if (fences.length === 0) continue;
    fences.sort((a, b) => a.f - b.f);
    entries.set(entry.e, { fences });
  }
  return entries;
}

/** A fence being changed by one event: its nodes are copied once, on the first node change. */
interface Draft {
  e: number;
  f: number;
  meta: UiFenceMeta;
  nodes: Map<string, UiNode> | ReadonlyMap<string, UiNode>;
  copied: boolean;
  live: UiLive | undefined;
}

/**
 * The `ui` ops of one `ops` or `runs` event, after its transcript ops. Ops apply in order; ids must resolve once the
 * whole event is in (a new fence names its roots before their nodes come). A fence that cannot take an op is dropped
 * until the next `sync`; the rest of the event still applies. An unknown op is skipped.
 */
export function applyUiOps(state: UiEntries, ops: readonly UiOp[] | undefined): UiEntries {
  if (ops === undefined || ops.length === 0) return state;
  const before = lostOf.get(state);
  const lost = new Set(before);
  const entries = new Map(state);
  const drafts = new Map<string, Draft>();
  let changed = false;
  let lostChanged = false;

  const fenceOf = (e: number, f: number): UiFenceState | undefined => entries.get(e)?.fences.find((x) => x.f === f);
  const draftOf = (e: number, f: number): Draft | undefined => {
    const at = place(e, f);
    const open = drafts.get(at);
    if (open !== undefined) return open;
    const fence = fenceOf(e, f);
    if (fence === undefined) return undefined;
    const draft: Draft = { e, f, meta: fence.meta, nodes: fence.nodes, copied: false, live: fence.live };
    drafts.set(at, draft);
    return draft;
  };
  const writable = (draft: Draft): Map<string, UiNode> => {
    if (!draft.copied) {
      draft.nodes = new Map(draft.nodes);
      draft.copied = true;
    }
    return draft.nodes as Map<string, UiNode>;
  };
  const removeFence = (e: number, f: number): void => {
    drafts.delete(place(e, f));
    const entry = entries.get(e);
    if (entry === undefined) return;
    const fences = entry.fences.filter((x) => x.f !== f);
    if (fences.length === entry.fences.length) return;
    if (fences.length === 0) entries.delete(e);
    else entries.set(e, { fences });
    changed = true;
  };
  const lose = (e: number, f: number): void => {
    lost.add(place(e, f));
    lostChanged = true;
    removeFence(e, f);
  };
  const forget = (keep: (e: number, f: number) => boolean): void => {
    for (const at of Array.from(lost)) {
      const [e, f] = placeOf(at);
      if (keep(e, f)) continue;
      lost.delete(at);
      lostChanged = true;
    }
  };

  for (const op of ops) {
    switch (op.op) {
      case 'cut': {
        for (const e of Array.from(entries.keys())) {
          if (e < op.from) continue;
          entries.delete(e);
          changed = true;
        }
        for (const [at, draft] of Array.from(drafts)) if (draft.e >= op.from) drafts.delete(at);
        forget((e) => e < op.from);
        continue;
      }
      case 'drop': {
        const entry = entries.get(op.e);
        if (entry !== undefined) for (const fence of entry.fences) if (fence.f >= op.from) removeFence(op.e, fence.f);
        for (const [at, draft] of Array.from(drafts)) if (draft.e === op.e && draft.f >= op.from) drafts.delete(at);
        forget((e, f) => e !== op.e || f < op.from);
        continue;
      }
      case 'fence':
      case 'node':
      case 'text':
      case 'kids':
      case 'del':
      case 'live':
        break;
      default:
        continue;
    }
    if (lost.has(place(op.e, op.f))) continue;
    if (op.op === 'fence') {
      const draft = draftOf(op.e, op.f);
      if (draft !== undefined) {
        draft.meta = op.meta;
        continue;
      }
      const entry = entries.get(op.e);
      const fresh: UiFenceState = { f: op.f, meta: op.meta, nodes: new Map() };
      const fences = [...(entry?.fences ?? []), fresh].sort((a, b) => a.f - b.f);
      entries.set(op.e, { fences });
      changed = true;
      drafts.set(place(op.e, op.f), {
        e: op.e,
        f: op.f,
        meta: op.meta,
        nodes: fresh.nodes,
        copied: true,
        live: undefined,
      });
      continue;
    }
    const draft = draftOf(op.e, op.f);
    if (draft === undefined) {
      lose(op.e, op.f);
      continue;
    }
    switch (op.op) {
      case 'node':
        writable(draft).set(op.node.id, op.node);
        break;
      case 'text': {
        const node = draft.nodes.get(op.id);
        if (node === undefined) {
          lose(op.e, op.f);
          break;
        }
        writable(draft).set(op.id, { ...node, text: (node.text ?? '') + op.append });
        break;
      }
      case 'kids': {
        const node = draft.nodes.get(op.id);
        if (node === undefined) {
          lose(op.e, op.f);
          break;
        }
        writable(draft).set(op.id, { ...node, kids: [...(node.kids ?? []), ...op.append] });
        break;
      }
      case 'del': {
        const nodes = writable(draft);
        for (const id of op.ids) nodes.delete(id);
        break;
      }
      case 'live':
        draft.live = op.live;
        break;
    }
  }

  for (const draft of drafts.values()) {
    if (!isWhole(draft.meta, draft.nodes)) {
      lose(draft.e, draft.f);
      continue;
    }
    const old = fenceOf(draft.e, draft.f);
    if (old === undefined) continue;
    if (old.meta === draft.meta && old.nodes === draft.nodes && old.live === draft.live) continue;
    const next: UiFenceState =
      draft.live === undefined
        ? { f: draft.f, meta: draft.meta, nodes: draft.nodes }
        : { f: draft.f, meta: draft.meta, nodes: draft.nodes, live: draft.live };
    const entry = entries.get(draft.e)!;
    entries.set(draft.e, { fences: entry.fences.map((x) => (x === old ? next : x)) });
    changed = true;
  }

  if (!changed && !lostChanged) return state;
  const out: UiEntries = changed ? entries : new Map(state);
  if (lost.size > 0) lostOf.set(out, lost);
  return out;
}

/**
 * How far the views of the newest answer are, of those from entry `from` on: it changes when a view comes and when it is
 * whole, and not when the user moves a control in it.
 */
export function viewsSince(ui: UiEntries, from: number): string {
  let newest = -1;
  for (const entry of ui.keys()) if (entry >= from && entry > newest) newest = entry;
  return (
    ui
      .get(newest)
      ?.fences.map(({ meta }) => meta.status)
      .join() ?? ''
  );
}

/** The fence of an entry by its ordinal. */
export function uiFence(entry: UiEntryState | undefined, ordinal: number): UiFenceState | undefined {
  return entry?.fences.find((fence) => fence.f === ordinal);
}
