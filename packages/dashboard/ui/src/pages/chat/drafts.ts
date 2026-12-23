/**
 * Window memory of the Chat page: the draft, the attached files, the "Plan first" value and the failed send per place and the last open
 * conversation per workspace. Prompt text and files are never written to storage; only the last used mode, the chosen model and
 * thinking level per mode and the last model picked per base are.
 */

import { ATTACH_MAX } from '../../../../src/chat/attachment-rule.js';
import { isThinkingLevel } from '../../../../src/chat/thinking-levels.js';
import { attachQueue, type DraftAttachment, type PdfDrawing } from '../../lib/chat-attachments';
import { CHAT } from '../../lib/chat-strings';
import { CHAT_MODES, LISTED_MODES, type ChatMode, type ListedMode, type ThinkingLevel } from '../../lib/chat-types';
import type { StripNotice } from './blockers';

/** The New screen of both modes shares one draft: it is one composer. */
export const NEW_PLACE = 'new';

/**
 * A PDF whose read runs: its chip shows from the start. `total` is null until the file is open; `bytes` are the JPEG
 * bytes of the pages drawn so far; `thumbnail` is page 1 once drawn. `stop` cancels the read when the chip is removed.
 */
export interface PendingPdf extends Omit<PdfDrawing, 'total'> {
  id: string;
  name: string;
  total: number | null;
  bytes: number;
  thumbnail: string | null;
  stop: AbortController;
}

const NO_PENDING: readonly PendingPdf[] = [];
const NO_ATTACHMENTS: readonly DraftAttachment[] = [];

/** A message whose send failed, kept for Retry until it is sent, a send from its place succeeds, or the place is gone. */
export interface FailedSend {
  text: string;
  files: readonly DraftAttachment[];
  /** What the failure shows over the composer; null when the thread's own end strip shows it. */
  strip: StripNotice | null;
  /** It was put back into the composer, so the composer holds it too. */
  restored: boolean;
}

/**
 * Work: the "Plan first" value the user set for a place, kept beside its draft. `seen`: the key of the conversation's
 * last mode line when it was set (null: none yet); a newer mode line takes over from it.
 */
export interface PlanArm {
  next: boolean;
  seen: string | null;
}

/** Where a new Work conversation starts: a folder, or none (the app makes it a new empty folder). */
export type FolderPick = { kind: 'folder'; path: string } | { kind: 'none' };

interface HostDraftBucket {
  drafts: Map<string, string>;
  attachments: Map<string, readonly DraftAttachment[]>;
  pending: Map<string, readonly PendingPdf[]>;
  /** How often `forgetPlace` removed each place: a read that started before a delete must not bring its files back. */
  forgets: Map<string, number>;
  lastPlace: Record<ChatMode, string | null>;
  /** Oldest first: a second failure does not take the place of the first. */
  failures: Map<string, readonly FailedSend[]>;
  plans: Map<string, PlanArm>;
  /** Places whose "no plan mode" notice already turned the chip off; the notice goes at the next send. */
  planNoticed: Set<string>;
  /** The place the user chose for the next Work conversation, in this window. */
  workPlace: FolderPick | null;
  /** The Work place bound to an unsent NEW_PLACE draft/attachment/failed send; cleared once NEW_PLACE is empty. */
  draftWorkPlace: FolderPick | null;
  /** The place of the open Work conversation currently on screen, if any. */
  openWorkPlace: { token: symbol; pick: FolderPick } | null;
}

function createHostDraftBucket(): HostDraftBucket {
  return {
    drafts: new Map(),
    attachments: new Map(),
    pending: new Map(),
    forgets: new Map(),
    lastPlace: { chat: null, work: null, personal: null },
    failures: new Map(),
    plans: new Map(),
    planNoticed: new Set(),
    workPlace: null,
    draftWorkPlace: null,
    openWorkPlace: null,
  };
}

const HOST_EPOCH_STRIDE = 0x100000;
let activeHostScope = 'local';
let hostSwitchGeneration = 0;
const buckets = new Map<string, HostDraftBucket>();

const listeners = new Set<() => void>();
const draftTextListeners = new Set<() => void>();
const hostScopeListeners = new Set<() => void>();

function bucketFor(scope: string): HostDraftBucket {
  let entry = buckets.get(scope);
  if (entry === undefined) {
    entry = createHostDraftBucket();
    buckets.set(scope, entry);
  }
  return entry;
}

function bucket(): HostDraftBucket {
  return bucketFor(activeHostScope);
}

export function sameFolderPick(a: FolderPick | null, b: FolderPick | null): boolean {
  if (a === b) return true;
  if (a === null || b === null) return false;
  if (a.kind !== b.kind) return false;
  return a.kind === 'none' || (b.kind === 'folder' && a.path === b.path);
}

function hasNewDraftContent(b: HostDraftBucket): boolean {
  return (
    (b.drafts.get(NEW_PLACE) ?? '') !== '' ||
    (b.attachments.get(NEW_PLACE)?.length ?? 0) > 0 ||
    (b.pending.get(NEW_PLACE)?.length ?? 0) > 0 ||
    b.failures.has(NEW_PLACE)
  );
}

function clearEmptyDraftWorkPlace(b: HostDraftBucket, place: string): boolean {
  if (place !== NEW_PLACE || b.draftWorkPlace === null || hasNewDraftContent(b)) return false;
  b.draftWorkPlace = null;
  return true;
}

/** Active host draft scope: `'local'` for This Mac, or `'remote:<hostId>'` in Remote Control mode. */
export function getDraftHostScope(): string {
  return activeHostScope;
}

/** Called immediately whenever the active host draft scope changes. */
export function subscribeHostScope(listener: () => void): () => void {
  hostScopeListeners.add(listener);
  return () => {
    hostScopeListeners.delete(listener);
  };
}

function hostScopeChanged(): void {
  for (const listener of Array.from(hostScopeListeners)) listener();
}

/**
 * Switch the active host draft bucket. Preserves drafts, attachments, and Work folder in the previous host's
 * bucket while cancelling any in-flight PDF reads from the previous host and notifying all subscribers.
 */
export function setDraftHostScope(scope: string): void {
  if (scope === activeHostScope) return;
  const outgoing = buckets.get(activeHostScope);
  if (outgoing !== undefined && outgoing.pending.size > 0) {
    for (const items of outgoing.pending.values()) {
      for (const item of items) item.stop.abort();
    }
    outgoing.pending.clear();
    clearEmptyDraftWorkPlace(outgoing, NEW_PLACE);
  }
  activeHostScope = scope;
  hostSwitchGeneration += 1;
  hostScopeChanged();
  draftTextChanged();
  changed();
}

/** Called after every change of the attached files, Work folder, or failed sends, whichever page made it. */
export function subscribeDrafts(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Called after every change of any place's draft text, whichever page or toast made it. */
export function subscribeDraftText(listener: () => void): () => void {
  draftTextListeners.add(listener);
  return () => {
    draftTextListeners.delete(listener);
  };
}

function changed(): void {
  for (const listener of listeners) listener();
}

function draftTextChanged(): void {
  for (const listener of draftTextListeners) listener();
}

/** One queue for every read of files into this store, whichever Chat mount started it. */
export const attachDrafts = attachQueue();

export function readDraftInScope(scope: string, place: string): string {
  return buckets.get(scope)?.drafts.get(place) ?? '';
}

export function writeDraftInScope(scope: string, place: string, text: string): void {
  const b = bucketFor(scope);
  if ((b.drafts.get(place) ?? '') === text) return;
  if (text === '') b.drafts.delete(place);
  else b.drafts.set(place, text);
  const clearedFolder = clearEmptyDraftWorkPlace(b, place);
  if (scope === activeHostScope) {
    draftTextChanged();
    if (clearedFolder) changed();
  }
}

export function readDraft(place: string): string {
  return readDraftInScope(activeHostScope, place);
}

export function writeDraft(place: string, text: string): void {
  writeDraftInScope(activeHostScope, place, text);
}

export function readAttachmentsInScope(scope: string, place: string): readonly DraftAttachment[] {
  return buckets.get(scope)?.attachments.get(place) ?? NO_ATTACHMENTS;
}

export function readAttachments(place: string): readonly DraftAttachment[] {
  return readAttachmentsInScope(activeHostScope, place);
}

/**
 * Per-place forget count within a specific host bucket (independent of host switches).
 * Used when restoring a cancelled or failed send back into its originating host's bucket,
 * while still blocking restoration if the conversation was deleted in that host.
 */
export function placeForgetEpochInScope(scope: string, place: string): number {
  return buckets.get(scope)?.forgets.get(place) ?? 0;
}

/**
 * Taken when a read or a send starts and given to its `writeAttachments` / `writePending` / `writeFailed`.
 * Encodes both the active host switch generation and per-place forget count so an async read from a previous
 * host or a deleted conversation can never write into the active host's bucket.
 */
export function placeEpoch(place: string): number {
  return hostSwitchGeneration * HOST_EPOCH_STRIDE + (bucket().forgets.get(place) ?? 0);
}

/** Writes attachments into `scope`'s bucket; dropped if `forgetPlace` removed `place` in `scope` since `forgetEpoch`. */
export function writeAttachmentsInScope(
  scope: string,
  place: string,
  items: readonly DraftAttachment[],
  forgetEpoch: number = placeForgetEpochInScope(scope, place),
): void {
  if (forgetEpoch !== placeForgetEpochInScope(scope, place)) return;
  const b = bucketFor(scope);
  if (items.length === 0) b.attachments.delete(place);
  else b.attachments.set(place, items);
  clearEmptyDraftWorkPlace(b, place);
  if (scope === activeHostScope) changed();
}

/** Dropped when `forgetPlace` removed the place or the active host switched after `epoch` was taken. */
export function writeAttachments(
  place: string,
  items: readonly DraftAttachment[],
  epoch: number = placeEpoch(place),
): void {
  if (epoch !== placeEpoch(place)) return;
  const b = bucket();
  if (items.length === 0) b.attachments.delete(place);
  else b.attachments.set(place, items);
  clearEmptyDraftWorkPlace(b, place);
  changed();
}

/** Moves the text and files of `from` to `to`, after what `to` holds. Files over {@link ATTACH_MAX} stay in `from`. */
export function moveDraft(from: string, to: string): void {
  const text = [readDraft(to), readDraft(from)].filter((part) => part.trim() !== '').join('\n\n');
  const files = [...readAttachments(to), ...readAttachments(from)];
  writeDraft(to, text);
  writeDraft(from, '');
  writeAttachments(to, files.slice(0, ATTACH_MAX));
  writeAttachments(from, files.slice(ATTACH_MAX));
}

export function readPendingInScope(scope: string, place: string): readonly PendingPdf[] {
  return buckets.get(scope)?.pending.get(place) ?? NO_PENDING;
}

export function readPending(place: string): readonly PendingPdf[] {
  return readPendingInScope(activeHostScope, place);
}

/** Adds, replaces (same id) or with `null` removes one pending PDF; dropped when the place was forgotten or host switched since `epoch`. */
export function writePending(
  place: string,
  id: string,
  item: PendingPdf | null,
  epoch: number = placeEpoch(place),
): void {
  if (epoch !== placeEpoch(place)) return;
  const items = readPending(place);
  const at = items.findIndex((entry) => entry.id === id);
  if (item === null && at === -1) return;
  const next = item === null ? items.filter((entry) => entry.id !== id) : [...items];
  if (item !== null) {
    if (at === -1) next.push(item);
    else next[at] = item;
  }
  const b = bucket();
  if (next.length === 0) b.pending.delete(place);
  else b.pending.set(place, next);
  clearEmptyDraftWorkPlace(b, place);
  changed();
}

/** The pending PDFs of a place whose draft is not among its attached files yet: a send now would go without them. */
export function drawingCount(place: string): number {
  const held = readAttachments(place);
  let count = 0;
  for (const entry of readPending(place)) if (!held.some((item) => item.id === entry.id)) count += 1;
  return count;
}

/** Cancels the read of a pending PDF and drops its chip; false when no read of that id runs. */
export function stopPending(place: string, id: string): boolean {
  const item = readPending(place).find((entry) => entry.id === id);
  if (item === undefined) return false;
  item.stop.abort();
  writePending(place, id, null);
  return true;
}

/** Every failed message of the place, oldest first. */
export function allFailedInScope(scope: string, place: string): readonly FailedSend[] {
  return buckets.get(scope)?.failures.get(place) ?? [];
}

/** The failed message that the place shows: the one the composer holds, else the oldest that has a strip. */
export function readFailedInScope(scope: string, place: string): FailedSend | null {
  const all = allFailedInScope(scope, place);
  return all.find(({ restored }) => restored) ?? all.find(({ strip }) => strip !== null) ?? all[0] ?? null;
}

export function readFailed(place: string): FailedSend | null {
  return readFailedInScope(activeHostScope, place);
}

/**
 * Keeps one more failed message in `scope`'s bucket; null forgets all of the place. Dropped if `forgetPlace` removed
 * `place` in `scope` since `forgetEpoch`.
 */
export function writeFailedInScope(
  scope: string,
  place: string,
  record: FailedSend | null,
  forgetEpoch: number = placeForgetEpochInScope(scope, place),
): void {
  if (forgetEpoch !== placeForgetEpochInScope(scope, place)) return;
  const b = bucketFor(scope);
  if (record === null) b.failures.delete(place);
  else b.failures.set(place, [...(b.failures.get(place) ?? []), record]);
  clearEmptyDraftWorkPlace(b, place);
  if (scope === activeHostScope) changed();
}

/** Dropped when `forgetPlace` removed the place or the active host switched after `epoch` was taken. */
export function writeFailed(place: string, record: FailedSend | null, epoch: number = placeEpoch(place)): void {
  if (epoch !== placeEpoch(place)) return;
  writeFailedInScope(activeHostScope, place, record);
}

/** One failed message goes, or `next` stands in its place; the others of the place stay. */
export function settleFailedInScope(
  scope: string,
  place: string,
  record: FailedSend,
  next: FailedSend | null = null,
): void {
  const b = bucketFor(scope);
  const all = b.failures.get(place);
  if (all === undefined || !all.includes(record)) return;
  const left = all.flatMap((item) => (item !== record ? [item] : next === null ? [] : [next]));
  if (left.length === 0) b.failures.delete(place);
  else b.failures.set(place, left);
  clearEmptyDraftWorkPlace(b, place);
  if (scope === activeHostScope) changed();
}

export function readPlan(place: string): PlanArm | null {
  return bucket().plans.get(place) ?? null;
}

export function writePlan(place: string, value: PlanArm | null): void {
  const { plans } = bucket();
  if (value === null) plans.delete(place);
  else plans.set(place, value);
  changed();
}

/** Whether the place's "no plan mode" notice still has to turn the chip off: true once per notice. */
export function takePlanNotice(place: string, shown: boolean): boolean {
  const { planNoticed } = bucket();
  if (!shown) {
    planNoticed.delete(place);
    return false;
  }
  if (planNoticed.has(place)) return false;
  planNoticed.add(place);
  return true;
}

export function lastPlaceOf(mode: ChatMode): string | null {
  return bucket().lastPlace[mode];
}

export function rememberPlace(mode: ChatMode, id: string): void {
  bucket().lastPlace[mode] = id;
}

/** A conversation that was deleted or is gone is nobody's place any more, scoped to `scope`'s host bucket. */
export function forgetPlaceInScope(scope: string, id: string): void {
  const b = bucketFor(scope);
  for (const mode of CHAT_MODES) if (b.lastPlace[mode] === id) b.lastPlace[mode] = null;
  const hadDraft = b.drafts.delete(id);
  b.attachments.delete(id);
  for (const item of b.pending.get(id) ?? NO_PENDING) item.stop.abort();
  b.pending.delete(id);
  b.failures.delete(id);
  b.plans.delete(id);
  b.planNoticed.delete(id);
  b.forgets.set(id, (b.forgets.get(id) ?? 0) + 1);
  clearEmptyDraftWorkPlace(b, id);
  if (scope === activeHostScope) {
    if (hadDraft) draftTextChanged();
    changed();
  }
}

/** A conversation that was deleted or is gone is nobody's place any more. */
export function forgetPlace(id: string): void {
  forgetPlaceInScope(activeHostScope, id);
}

/** Null: no pick in this window for `scope`. */
export function chosenFolderInScope(scope: string): FolderPick | null {
  return buckets.get(scope)?.workPlace ?? null;
}

/** Null: no pick in this window for the active host. */
export function chosenFolder(): FolderPick | null {
  return chosenFolderInScope(activeHostScope);
}

/** Sets the explicit New Work folder for `scope`'s bucket only, never touching another host's bucket. */
export function chooseFolderInScope(scope: string, pick: FolderPick | null): void {
  const b = bucketFor(scope);
  const samePlace = sameFolderPick(b.workPlace, pick);
  const clearedDraft = b.draftWorkPlace !== null;
  if (samePlace && !clearedDraft) return;
  b.workPlace = pick;
  b.draftWorkPlace = null;
  if (scope === activeHostScope) changed();
}

export function chooseFolder(pick: FolderPick | null): void {
  chooseFolderInScope(activeHostScope, pick);
}

/** The Work place bound to an unsent NEW_PLACE draft in `scope`, or null. */
export function readNewDraftFolderInScope(scope: string): FolderPick | null {
  const b = buckets.get(scope);
  return b !== undefined && hasNewDraftContent(b) ? b.draftWorkPlace : null;
}

/** The Work place bound to an unsent NEW_PLACE draft in the active host, or null. */
export function readNewDraftFolder(): FolderPick | null {
  return readNewDraftFolderInScope(activeHostScope);
}

/** Binds `pick` to the active unsent NEW_PLACE draft in `scope` when no explicit folder is chosen yet. */
export function bindNewDraftFolderInScope(scope: string, pick: FolderPick): void {
  const b = bucketFor(scope);
  if (b.workPlace !== null || !hasNewDraftContent(b) || sameFolderPick(b.draftWorkPlace, pick)) return;
  b.draftWorkPlace = pick;
  if (scope === activeHostScope) changed();
}

/** The reusable New Work place of a Work conversation, or null for Chat or an invalid/unknown folder. */
export function conversationPlace(item: {
  mode: ChatMode;
  folder: string | null;
  noFolder?: boolean;
  cwdProblem?: unknown;
}): FolderPick | null {
  if (item.mode !== 'work') return null;
  if (item.noFolder === true) return { kind: 'none' };
  if (item.cwdProblem !== undefined || item.folder === null || item.folder === '') return null;
  return { kind: 'folder', path: item.folder };
}

/** Records (or clears, if owned by `token`) the open Work conversation's place for `scope`. */
export function setOpenWorkPlaceInScope(scope: string, token: symbol, pick: FolderPick | null): void {
  const b = buckets.get(scope);
  if (pick === null) {
    if (b?.openWorkPlace?.token === token) b.openWorkPlace = null;
    return;
  }
  bucketFor(scope).openWorkPlace = { token, pick };
}

/** Pins the currently open Work conversation's place as the New Work folder, when one is open on the active host. */
export function pinOpenWorkFolder(): void {
  const open = bucket().openWorkPlace;
  if (open !== null) chooseFolder(open.pick);
}

/** With no pick in this window: the place of the newest Work conversation, else none. */
export function defaultPick(
  rows: ReadonlyArray<{ cwd: string | null; updatedAt: number; noFolder?: boolean }>,
): FolderPick {
  let newest: (typeof rows)[number] | null = null;
  for (const row of rows) if (newest === null || row.updatedAt > newest.updatedAt) newest = row;
  if (newest === null || newest.noFolder === true || newest.cwd === null || newest.cwd === '') return { kind: 'none' };
  return { kind: 'folder', path: newest.cwd };
}

/** The place of the next Work conversation: a pick, or none yet (`loading`: the Work list is on its way; `unset`: it failed). */
export type NewPlace = FolderPick | { kind: 'loading' } | { kind: 'unset' };

/** The default Work place latched for one New Work visit so a Work list reload never silently changes its folder. */
export interface SettledPlace {
  hostScope: string;
  visit: string;
  pick: FolderPick;
}

type ListedRows = ReadonlyArray<{ cwd: string | null; updatedAt: number; noFolder?: boolean }>;

/**
 * The window's pick, else the place of the newest Work conversation once the Work list is in. Before that there is no
 * place: a send would start without a folder the person did not pick. A list that failed gives no default.
 */
export function newPlace(choice: FolderPick | null, list: { rows: ListedRows | undefined; failed: boolean }): NewPlace {
  if (choice !== null) return choice;
  if (list.rows !== undefined) return defaultPick(list.rows);
  return list.failed ? { kind: 'unset' } : { kind: 'loading' };
}

/**
 * The New Work screen's place, stabilized for the active visit and host once fresh Work data arrives. An explicit
 * `choice` always wins; else a `draftChoice` bound to an unsent draft holds across remounts; otherwise the first
 * concrete non-refreshing default (`folder` or `none`) while `active` holds across subsequent list reloads (for
 * example deleting the last conversation in that folder) until a new visit, host switch, or explicit choice.
 */
export function settleNewPlace(
  prev: SettledPlace | null,
  input: {
    choice: FolderPick | null;
    draftChoice?: FolderPick | null;
    list: { rows: ListedRows | undefined; failed: boolean; refreshing?: boolean };
    hostScope: string;
    visit: string;
    active: boolean;
  },
): { place: NewPlace; settled: SettledPlace | null } {
  if (input.choice !== null) return { place: input.choice, settled: null };
  const kept = prev !== null && prev.hostScope === input.hostScope && prev.visit === input.visit ? prev : null;
  if (input.draftChoice != null) {
    const settled =
      kept !== null && sameFolderPick(kept.pick, input.draftChoice)
        ? kept
        : { hostScope: input.hostScope, visit: input.visit, pick: input.draftChoice };
    return { place: input.draftChoice, settled };
  }
  if (kept !== null) return { place: kept.pick, settled: kept };
  const resolved = newPlace(null, input.list);
  if (
    input.active &&
    input.list.refreshing !== true &&
    !input.list.failed &&
    (resolved.kind === 'folder' || resolved.kind === 'none')
  ) {
    return { place: resolved, settled: { hostScope: input.hostScope, visit: input.visit, pick: resolved } };
  }
  return { place: resolved, settled: null };
}

/** Why Send and a move up wait for the place; undefined once there is one. */
export function placeBlock(place: NewPlace): string | undefined {
  if (place.kind === 'loading') return CHAT.folderLoading;
  if (place.kind === 'unset') return CHAT.folderUnsetBlock;
  return undefined;
}

/** The folder of a place; null for none, and while there is no place yet. */
export function pickPath(pick: NewPlace): string | null {
  return pick.kind === 'folder' ? pick.path : null;
}

/** The folder a mode draft is for: a path, null for none, undefined while there is no place yet. */
function draftFolder(place: NewPlace): string | null | undefined {
  if (place.kind === 'folder') return place.path;
  return place.kind === 'none' ? null : undefined;
}

/** The New Work screen's mode draft: the host keeps a mode picked there for this id and folder only. */
export interface ModeDraft {
  id: string;
  /** Undefined: made before the place was known. */
  folder: string | null | undefined;
  visit: string;
  mode: ChatMode;
}

/**
 * The mode draft for the screen now (the same object when it holds). A new id when the visit, the mode or a known
 * folder changes, so a mode picked for one folder never reaches another; a draft made before the place was known
 * takes the first place with its id, so the Work list coming in loses nothing.
 */
export function nextModeDraft(
  draft: ModeDraft,
  now: { place: NewPlace; visit: string; mode: ChatMode },
  newId: () => string,
): ModeDraft {
  const folder = draftFolder(now.place);
  const moved = draft.folder !== undefined && folder !== undefined && draft.folder !== folder;
  if (draft.visit !== now.visit || draft.mode !== now.mode || moved)
    return { id: newId(), folder, visit: now.visit, mode: now.mode };
  if (draft.folder === undefined && folder !== undefined) return { ...draft, folder };
  return draft;
}

/** A fresh mode draft for the screen now. */
export function firstModeDraft(now: { place: NewPlace; visit: string; mode: ChatMode }, id: string): ModeDraft {
  return { id, folder: draftFolder(now.place), visit: now.visit, mode: now.mode };
}

/** The longest file name the agent can make: it keeps a folder's conversations under its encoded path. */
const AGENT_NAME_BYTES = 255;

/** The agent keeps this folder's conversations in a directory named by the encoded path, and that name is too long. */
export function folderTooLong(path: string): boolean {
  return encodeURIComponent(path).length > AGENT_NAME_BYTES;
}

/** The newest distinct folders of the Work list, at most `n`; the folders the app made for No folder are not offered. */
export function recentFolders(
  rows: ReadonlyArray<{ cwd: string | null; updatedAt: number; noFolder?: boolean }>,
  n = 6,
): string[] {
  const out: string[] = [];
  for (const row of [...rows].sort((a, b) => b.updatedAt - a.updatedAt)) {
    if (row.noFolder === true || row.cwd === null || row.cwd === '' || out.includes(row.cwd)) continue;
    out.push(row.cwd);
    if (out.length === n) break;
  }
  return out;
}

const MODE_KEY = 'mlx-node:chat-mode:v1';
/** The thinking level a new conversation starts with, per mode. */
const THINKING_KEY = 'mlx-node:chat-thinking:v1';
/** The last model picked per base, in both modes: `{ [base in lower case]: id }`. */
const VARIANT_KEY = 'mlx-node:chat-variant:v1';

/** The modes the Chat page switches between. */
export function isChatMode(value: string | null | undefined): value is ListedMode {
  return LISTED_MODES.some((mode) => mode === value);
}

export function storedMode(): ListedMode {
  try {
    const value = globalThis.localStorage?.getItem(MODE_KEY);
    return isChatMode(value) ? value : 'chat';
  } catch {
    return 'chat';
  }
}

export function storeMode(mode: ChatMode): void {
  try {
    globalThis.localStorage?.setItem(MODE_KEY, mode);
  } catch {
    // The mode still applies to this window.
  }
}

export function storedThinking(mode: ChatMode): ThinkingLevel | undefined {
  try {
    const raw = globalThis.localStorage?.getItem(THINKING_KEY);
    if (raw === null || raw === undefined) return undefined;
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== 'object' || parsed === null) return undefined;
    const value = (parsed as Record<string, unknown>)[mode];
    return isThinkingLevel(value) ? value : undefined;
  } catch {
    return undefined;
  }
}

export function storeThinking(mode: ChatMode, level: ThinkingLevel): void {
  try {
    const raw = globalThis.localStorage?.getItem(THINKING_KEY);
    let current: Record<string, unknown> = {};
    if (raw !== null && raw !== undefined) {
      const parsed: unknown = JSON.parse(raw);
      if (typeof parsed === 'object' && parsed !== null) current = parsed as Record<string, unknown>;
    }
    globalThis.localStorage?.setItem(THINKING_KEY, JSON.stringify({ ...current, [mode]: level }));
  } catch {
    // The choice still applies to this window.
  }
}

/** The last model picked per base (keys in lower case); empty when storage is unreadable. */
export function pickedVariants(): Record<string, string> {
  try {
    const raw = globalThis.localStorage?.getItem(VARIANT_KEY);
    if (raw === null || raw === undefined) return {};
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return {};
    const out: Record<string, string> = {};
    for (const [base, id] of Object.entries(parsed)) if (typeof id === 'string') out[base] = id;
    return out;
  } catch {
    return {};
  }
}

export function storeVariant(base: string, id: string): void {
  try {
    globalThis.localStorage?.setItem(VARIANT_KEY, JSON.stringify({ ...pickedVariants(), [base.toLowerCase()]: id }));
  } catch {
    // The pick still applies to this window.
  }
}
