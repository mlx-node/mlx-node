/**
 * What the user wrote and has not drawn yet. It outlives the page: the words, the attached pictures and the choices
 * of the gallery's box and of each open picture's box, and the changes that wait for the picture now drawn.
 */

import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { subscribeConnection } from '../../lib/connection';
import { errMessage } from '../../lib/errors';
import { normalizeMime, readFileAsDataUrl } from '../../lib/file-read';
import { DEFAULT_SHAPE, shapeById, shapeSize, type ImageSize } from '../../lib/images/shapes';
import { imagesDevice, imagesNow, onImageOutcome } from '../../lib/images/store';
import { IMAGES } from '../../lib/images/strings';
import type {
  ImageJob,
  ImageRecord,
  ImageRunInput,
  ImageSourceInput,
  ImageSpeed,
  ImagesState,
  ImageTask,
} from '../../lib/images/types';
import { isRemoteControlSession } from '../../lib/remote';
import { toast } from '../../lib/toast';
import { kept } from '../system-one/kept-state';

/** A picture in the box: one of the saved ones, or bytes the user gave. */
export type DraftPicture =
  | { key: string; kind: 'saved'; imageId: string }
  | { key: string; kind: 'given'; name: string; mimeType: string; blob: Blob };

export interface Draft {
  text: string;
  pictures: readonly DraftPicture[];
  /** The open picture was taken out of the box: the words make a new one. */
  detached: boolean;
}

export interface Choices {
  shape: string;
  /** The shape of a change; null keeps the picture's own. */
  editShape: string | null;
  large: boolean;
  speed: ImageSpeed;
  /** null: new each time. */
  seed: number | null;
  leaveOut: string;
  /** Expand short prompts with the prompt rewriter when installed. */
  rewritePrompt: boolean;
}

/** Shape id that lets the prompt rewriter pick the aspect ratio. */
export const AUTO_SHAPE = 'auto';

/** A change written while its picture is still drawn; it starts on the finished picture. */
export interface HeldChange {
  id: string;
  afterJobId: string;
  draft: Draft;
  choices: Choices;
}

/** What a run was sent with. The host drops a stopped run's given pictures, so the window keeps them for another try. */
interface SentRun {
  draft: Draft;
  openId: string | null;
  choices: Choices;
}

/** The box of the gallery, the empty page and a first picture that did not come. */
export const NEW_DRAFT = 'new';
/** The box shown while run `jobId` draws. Its words move to the picture when it is done. */
export const runDraft = (jobId: string): string => `run:${jobId}`;

/** The engine's limits (`MAX_EDIT_IMAGES`, `MAX_INPUT_IMAGE_BYTES`, `MAX_TOTAL_INPUT_IMAGE_BYTES`). */
export const MAX_PICTURES = 16;
const MAX_PICTURE_BYTES = 32 * 1024 * 1024;
const MAX_ALL_BYTES = 256 * 1024 * 1024;
/** A controlled device ends a connection that sends more than 48 MiB at once, and base64 adds a third. */
const MAX_ALL_REMOTE_BYTES = 32 * 1024 * 1024;
/** One draws and four wait. */
export const MAX_RUNS = 5;

export const EMPTY_DRAFT: Draft = { text: '', pictures: [], detached: false };

export const draftsCell = kept<Readonly<Record<string, Draft>>>({});
export const choicesCell = kept<Choices>({
  shape: AUTO_SHAPE,
  editShape: null,
  large: false,
  speed: 'fine',
  seed: null,
  leaveOut: '',
  rewritePrompt: true,
});
export const heldCell = kept<readonly HeldChange[]>([]);
export interface StoppedRun {
  job: ImageJob;
  device: string | null;
  /** The box its words went back to. */
  at: string;
  /** What Stop put in that box, null when it held other words. */
  back: Draft | null;
  sent: SentRun | null;
  /** The changes that waited for it. They follow the next run of that box. */
  held: readonly HeldChange[];
}
/** The last run the user stopped, until its box sends again or it is dismissed. */
export const stoppedCell = kept<StoppedRun | null>(null);

/** The stopped run whose notice box `key` shows. One of another device stays quiet until that one is connected. */
export function stoppedAt(stopped: StoppedRun | null, key: string): StoppedRun | null {
  return stopped?.at === key && stopped.device === imagesDevice() ? stopped : null;
}
/** The last send the host refused. */
export const sendErrorCell = kept<string | null>(null);
/** Send the box as soon as the engine answers: the user pressed Start with words in it. */
export const drawWhenReadyCell = kept<string | null>(null);
// The next port can be another device, and these words were not meant for it.
subscribeConnection(() => drawWhenReadyCell.set(null));
/** What the box does when the page opens: asked for in the palette and in Chat. */
export const composerRequestCell = kept<'focus' | 'pick' | null>(null);

export function draftOf(drafts: Readonly<Record<string, Draft>>, key: string): Draft {
  return drafts[key] ?? EMPTY_DRAFT;
}

export function patchDraft(key: string, patch: Partial<Draft>): void {
  draftsCell.set((drafts) => ({ ...drafts, [key]: { ...draftOf(drafts, key), ...patch } }));
}

function dropDraft(key: string): void {
  draftsCell.set((drafts) => {
    const rest = { ...drafts };
    delete rest[key];
    return rest;
  });
}

let nextKey = 0;
function newKey(): string {
  nextKey += 1;
  return `p${nextKey}`;
}

export function savedPicture(imageId: string): DraftPicture {
  return { key: newKey(), kind: 'saved', imageId };
}

const DIRECT_TYPES = ['image/png', 'image/jpeg', 'image/webp'];

/** PNG, JPEG and WebP go as they are. Any other picture this window can read goes as a PNG. */
async function usableBlob(file: Blob, mimeType: string): Promise<{ blob: Blob; mimeType: string } | null> {
  if (DIRECT_TYPES.includes(mimeType)) return { blob: file, mimeType };
  if (!mimeType.startsWith('image/') && mimeType !== '') return null;
  try {
    const bitmap = await createImageBitmap(file);
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const ctx = canvas.getContext('2d');
    if (ctx === null) return null;
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    return { blob: await canvas.convertToBlob({ type: 'image/png' }), mimeType: 'image/png' };
  } catch {
    return null;
  }
}

/** Adds the given pictures to a box, and says which ones cannot be used. `taken` pictures are there besides its own. */
export async function addPictures(key: string, files: readonly (File | Blob)[], taken = 0): Promise<void> {
  const words = IMAGES.composer;
  for (const file of files) {
    const name = file instanceof File && file.name !== '' ? file.name : IMAGES.tile.untitled;
    const usable = await usableBlob(file, file instanceof File ? normalizeMime(file) : file.type);
    const { pictures } = draftOf(draftsCell.get(), key);
    const all = pictures.reduce((sum, item) => sum + (item.kind === 'given' ? item.blob.size : 0), 0);
    if (usable === null) toast.error(fill(words.badType, { name }));
    else if (usable.blob.size > MAX_PICTURE_BYTES) toast.error(fill(words.tooBig, { name }));
    else if (all + usable.blob.size > (isRemoteControlSession() ? MAX_ALL_REMOTE_BYTES : MAX_ALL_BYTES))
      toast.error(words.allTooBig);
    else if (pictures.length + taken >= MAX_PICTURES) {
      toast.error(fill(words.tooMany, { n: MAX_PICTURES }));
      return;
    } else {
      patchDraft(key, { pictures: [...pictures, { key: newKey(), kind: 'given', name, ...usable }] });
    }
  }
}

export function removePicture(key: string, pictureKey: string): void {
  const { pictures } = draftOf(draftsCell.get(), key);
  patchDraft(key, { pictures: pictures.filter((item) => item.key !== pictureKey) });
}

async function sourceOf(picture: DraftPicture): Promise<ImageSourceInput> {
  if (picture.kind === 'saved') return { imageId: picture.imageId };
  const dataUrl = await readFileAsDataUrl(picture.blob);
  return {
    dataBase64: dataUrl.slice(dataUrl.indexOf(',') + 1),
    mimeType: picture.mimeType,
    name: picture.name,
  };
}

/** Whether prompt rewriting will run for the active task. */
export function effectiveRewritePrompt(choices: Choices, promptRewriterReady: boolean): boolean {
  return choices.rewritePrompt && promptRewriterReady;
}

/** The size a box asks for; null keeps the shape of the last picture or lets the prompt rewriter pick it. */
export function wantedSize(choices: Choices, editing: boolean, rewriteActive = false): ImageSize | null {
  const id = editing ? choices.editShape : choices.shape;
  if (id === null) return null;
  if (id === AUTO_SHAPE) return rewriteActive ? null : editing ? null : shapeSize(DEFAULT_SHAPE, choices.large);
  return shapeSize(shapeById(id), choices.large);
}

export async function inputOf(
  draft: Draft,
  openId: string | null,
  choices: Choices,
  state: ImagesState | null = imagesNow(),
): Promise<ImageRunInput> {
  const open = openId === null || draft.detached ? [] : [{ imageId: openId }];
  const sources = [...open, ...(await Promise.all(draft.pictures.map(sourceOf)))];
  const task: ImageTask = sources.length > 0 ? 'edit' : 'create';
  const promptRewriterReady = state?.models[task].promptRewriterReady === true;
  const rewriteActive = effectiveRewritePrompt(choices, promptRewriterReady);
  const shapeId = task === 'edit' ? choices.editShape : choices.shape;
  const isAutoShape = rewriteActive && shapeId === AUTO_SHAPE;
  const size = wantedSize(choices, task === 'edit', rewriteActive);
  const leaveOut = choices.leaveOut.trim();
  return {
    prompt: draft.text.trim(),
    sources,
    speed: choices.speed,
    ...(size === null ? {} : { size }),
    ...(choices.seed === null ? {} : { seed: choices.seed }),
    ...(leaveOut !== '' ? { leaveOut } : {}),
    ...(!choices.rewritePrompt ? { rewritePrompt: false } : {}),
    ...(isAutoShape ? { autoSize: true, targetResolution: choices.large ? 2048 : 1024 } : {}),
  };
}

/** The host decodes and saves given pictures before it answers. */
const RUN_CALL_MS = 120_000;

async function start(input: ImageRunInput): Promise<string> {
  const { jobId } = await mutate<{ jobId: string }>('POST', '/images/run', input, { timeoutMs: RUN_CALL_MS });
  return jobId;
}

const sentRuns = new Map<string, SentRun>();
/** What a failed run was sent with and the changes that waited for it, for Try again. */
const failedRuns = new Map<string, { device: string | null; sent: SentRun | null; held: readonly HeldChange[] }>();
/** Changes that waited behind one the host refused, by the box its words went back to. They follow its next run. */
const refusedHeld = new Map<string, readonly HeldChange[]>();

/** Puts changes that waited for a run that came to nothing behind run `jobId`. */
function holdAgain(held: readonly HeldChange[], jobId: string): void {
  if (held.length > 0) heldCell.set((all) => [...all, ...held.map((item) => ({ ...item, afterJobId: jobId }))]);
}

/** Run `to` draws the failed run `from` again. */
export function retriedRun(from: string, to: string): void {
  const failed = failedRuns.get(from);
  if (failed === undefined) return;
  failedRuns.delete(from);
  if (failed.sent !== null) sentRuns.set(to, failed.sent);
  holdAgain(failed.held, to);
}

/** Forgets the failed runs that the host no longer offers to try again. */
function dropFailedRuns(): void {
  const offered = new Set(imagesNow()?.failures.map((failure) => failure.job.id));
  for (const [jobId, { device }] of failedRuns) {
    if (!offered.has(jobId) && device === imagesDevice()) failedRuns.delete(jobId);
  }
}

async function startSent(sent: SentRun): Promise<string> {
  const jobId = await start(await inputOf(sent.draft, sent.openId, sent.choices));
  sentRuns.set(jobId, sent);
  return jobId;
}

/**
 * Sends a box. Its words leave at once and come back when the host refuses. Answers the run's id, or null.
 * `openId` is the saved picture that is open with the box.
 */
export async function sendDraft(key: string, openId: string | null): Promise<string | null> {
  const draft = draftOf(draftsCell.get(), key);
  if (draft.text.trim() === '') return null;
  sendErrorCell.set(null);
  const stopped = stoppedCell.get();
  const here = stoppedAt(stopped, key);
  // Changes that wait in another box stay there.
  if (here !== null || stopped?.held.length === 0) stoppedCell.set(null);
  patchDraft(key, EMPTY_DRAFT);
  try {
    const jobId = await startSent({ draft, openId, choices: choicesCell.get() });
    holdAgain([...(here?.held ?? []), ...(refusedHeld.get(key) ?? [])], jobId);
    refusedHeld.delete(key);
    return jobId;
  } catch (error) {
    moveWords(draft, key);
    stoppedCell.set((now) => now ?? stopped);
    sendErrorCell.set(errMessage(error));
    return null;
  }
}

/** Holds a change for the picture run `jobId` draws now. */
export function holdDraft(key: string, jobId: string): void {
  const draft = draftOf(draftsCell.get(), key);
  if (draft.text.trim() === '') return;
  heldCell.set((held) => [...held, { id: newKey(), afterJobId: jobId, draft, choices: choicesCell.get() }]);
  dropDraft(key);
}

export function dropHeld(id: string): void {
  heldCell.set((held) => held.filter((item) => item.id !== id));
}

/** Closes the notice of the stopped run. Its words stay in the box, its waiting changes go. */
export function dismissStopped(): void {
  stoppedCell.set(null);
}

export async function varyPicture(imageId: string, speed: ImageSpeed): Promise<string | null> {
  sendErrorCell.set(null);
  stoppedCell.set((stopped) => (stopped === null || stopped.held.length === 0 ? null : stopped));
  try {
    return await start({ prompt: '', sources: [], speed, variationOf: imageId });
  } catch (error) {
    sendErrorCell.set(errMessage(error));
    return null;
  }
}

let askingAgain = false;

/** Draws the stopped run again as it was. The words stay in the box until the host takes the run. */
export async function drawAgain(): Promise<string | null> {
  const stopped = stoppedCell.get();
  if (stopped === null || askingAgain) return null;
  const { job, sent, at, back, held } = stopped;
  sendErrorCell.set(null);
  askingAgain = true;
  try {
    const jobId = await startAgain(job, sent);
    holdAgain(held, jobId);
    if (stoppedCell.get() === stopped) stoppedCell.set(null);
    if (back !== null && sameDraft(draftOf(draftsCell.get(), at), back)) patchDraft(at, EMPTY_DRAFT);
    return jobId;
  } catch (error) {
    sendErrorCell.set(errMessage(error));
    return null;
  } finally {
    askingAgain = false;
  }
}

/** Reconstructs a run input from a stopped `ImageJob` when this tab does not hold the original `SentRun`. */
export function againInputOf(job: ImageJob): ImageRunInput {
  if (job.kind === 'variation' && job.parentId !== null) {
    return { prompt: '', sources: [], speed: job.speed, variationOf: job.parentId };
  }
  return {
    prompt: job.prompt,
    sources: job.sourceIds.map((imageId) => ({ imageId })),
    ...(job.autoSize === true ? { autoSize: true } : { size: { width: job.width, height: job.height } }),
    speed: job.speed,
    ...(job.seed === null ? {} : { seed: job.seed }),
    ...(job.leaveOut === '' ? {} : { leaveOut: job.leaveOut }),
    ...(job.rewritePrompt === undefined ? {} : { rewritePrompt: job.rewritePrompt }),
    ...(job.targetResolution === undefined ? {} : { targetResolution: job.targetResolution }),
  };
}

function startAgain(job: ImageJob, sent: SentRun | null): Promise<string> {
  if (sent !== null) return startSent({ ...sent, choices: { ...sent.choices, seed: job.seed } });
  return start(againInputOf(job));
}

/** Where a stopped run's words go: a box, and the saved picture that is open with it. */
export interface WordsBack {
  key: string;
  openId: string | null;
}

/** The box a run came from: its family's, or the gallery's when nothing of that family is drawn yet. */
export function boxOfRun(job: ImageJob): WordsBack {
  const { familyId, parentId } = job;
  const drawn = imagesNow()?.images.some((item) => item.familyId === familyId && item.kind !== 'import') === true;
  return familyId === null || !drawn ? { key: NEW_DRAFT, openId: null } : { key: familyId, openId: parentId };
}

/** The box on screen while run `job` can be stopped: that of the open picture, else the one the run came from. */
export function boxOnScreen(job: ImageJob, open: ImageRecord | null): WordsBack {
  return open === null ? boxOfRun(job) : { key: open.familyId, openId: open.id };
}

/** Puts a run's words and pictures back, unless the box is in use by now. Answers what it put there. */
function giveBack(job: ImageJob, sent: SentRun | null, { key, openId }: WordsBack): Draft | null {
  if (job.kind === 'variation' || !isEmpty(draftOf(draftsCell.get(), key))) return null;
  // Out of its own box, the open picture is one of the pictures.
  const open = sent !== null && sent.openId !== null && !sent.draft.detached ? [savedPicture(sent.openId)] : [];
  const all = sent === null ? job.sourceIds.map(savedPicture) : [...open, ...sent.draft.pictures];
  const isOpen = (picture: DraftPicture): boolean => picture.kind === 'saved' && picture.imageId === openId;
  const back: Draft = {
    text: job.prompt,
    pictures: all.filter((picture) => !isOpen(picture)),
    detached: openId !== null && !all.some(isOpen),
  };
  patchDraft(key, back);
  return back;
}

const stopping = new Map<string, WordsBack>();

/** Stops a run. With no `back`, its words are dropped with it: a run taken out of the line. */
export async function stopRun(job: ImageJob, back: WordsBack | null): Promise<void> {
  if (back !== null) stopping.set(job.id, back);
  try {
    await mutate('POST', `/images/jobs/${encodeURIComponent(job.id)}/cancel`);
  } catch (error) {
    stopping.delete(job.id);
    toast.error(back === null ? IMAGES.tile.removeFailed : IMAGES.notice.stopFailed, {
      description: errMessage(error),
    });
  }
}

const isEmpty = ({ text, pictures }: Draft): boolean => text.trim() === '' && pictures.length === 0;

function sameDraft(a: Draft, b: Draft): boolean {
  return (
    a.text === b.text &&
    a.detached === b.detached &&
    a.pictures.length === b.pictures.length &&
    a.pictures.every((picture, index) => picture.key === b.pictures[index]?.key)
  );
}

/** Puts words and pictures in a box. A box in use keeps its own, and these come after. */
function moveWords(draft: Draft, key: string): void {
  const box = draftOf(draftsCell.get(), key);
  if (isEmpty(draft)) return;
  if (isEmpty(box)) patchDraft(key, draft);
  else {
    const text = [box.text, draft.text].filter((words) => words.trim() !== '').join('\n');
    patchDraft(key, { text, pictures: [...box.pictures, ...draft.pictures] });
  }
}

const runListeners = new Set<(from: string, to: string) => void>();

/** Called when a held change starts: run `from` ended and run `to` draws on its picture. */
export function onHeldStart(listener: (from: string, to: string) => void): () => void {
  runListeners.add(listener);
  return () => {
    runListeners.delete(listener);
  };
}

async function startHeld(jobId: string, recordId: string): Promise<void> {
  const [first, ...rest] = heldCell.get().filter((item) => item.afterJobId === jobId);
  if (first === undefined) return;
  dropHeld(first.id);
  try {
    const next = await startSent({ draft: first.draft, openId: recordId, choices: first.choices });
    heldCell.set((held) =>
      held.map((item) => (rest.some((later) => later.id === item.id) ? { ...item, afterJobId: next } : item)),
    );
    for (const listener of runListeners) listener(jobId, next);
  } catch (error) {
    sendErrorCell.set(errMessage(error));
    heldCell.set((held) => held.filter((item) => item.afterJobId !== jobId));
    const family = imagesNow()?.images.find((record) => record.id === recordId)?.familyId;
    const key = family ?? NEW_DRAFT;
    const free = family === undefined || isEmpty(draftOf(draftsCell.get(), key));
    if (free) moveWords(first.draft, key);
    if (family !== undefined) refusedHeld.set(family, free ? rest : [first, ...rest]);
  }
}

onImageOutcome((outcome) => {
  const { job } = outcome;
  const typed = draftOf(draftsCell.get(), runDraft(job.id));
  dropDraft(runDraft(job.id));
  if (outcome.kind === 'done') {
    sentRuns.delete(job.id);
    moveWords(typed, outcome.record.familyId);
    void startHeld(job.id, outcome.record.id);
    return;
  }
  const sent = sentRuns.get(job.id) ?? null;
  sentRuns.delete(job.id);
  const held = heldCell.get().filter((item) => item.afterJobId === job.id);
  if (held.length > 0) heldCell.set((all) => all.filter((item) => item.afterJobId !== job.id));
  const asked = stopping.get(job.id);
  stopping.delete(job.id);
  if (outcome.kind === 'failed') {
    dropFailedRuns();
    failedRuns.set(job.id, { device: imagesDevice(), sent, held });
    moveWords(typed, boxOfRun(job).key);
    return;
  }
  if (asked !== undefined) {
    const back = giveBack(job, sent, asked);
    moveWords(typed, asked.key);
    stoppedCell.set({ job, device: imagesDevice(), at: asked.key, back, sent, held });
    return;
  }
  const { key } = boxOfRun(job);
  for (const draft of [typed, ...held.map((change) => change.draft)]) moveWords(draft, key);
});

/** Opens a picture from elsewhere in the app in the gallery's box. */
export function takePicture(blob: Blob, name: string): void {
  composerRequestCell.set('focus');
  void addPictures(NEW_DRAFT, [new File([blob], name, { type: blob.type })]);
}

/** Puts words from elsewhere in the app in the gallery's box. */
export function takeWords(text: string): void {
  if (text.trim() !== '') patchDraft(NEW_DRAFT, { text });
  composerRequestCell.set('focus');
}
