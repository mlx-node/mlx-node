import { Paperclip } from 'lucide-react';
import {
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';

import {
  ATTACH_MAX,
  type AttachmentInput,
  estimateTokens,
  WINDOW_SHARE,
} from '../../../../../src/chat/attachment-rule.js';
import { type AttachmentChipItem, AttachmentStrip } from '../../../components/arc-x/attachment-strip/attachment-strip';
import { IconButton } from '../../../components/arc-x/icon-button/icon-button';
import { THREAD } from '../../../components/personal/thread-strings';
import { useNow } from '../../../components/wait-clock';
import {
  type DraftAttachment,
  draftTokens,
  drawCaption,
  drawCount,
  drawingNow,
  type PdfWatch,
} from '../../../lib/chat-attachments';
import { CHAT, fill } from '../../../lib/chat-strings';
import { formatNumber } from '../../../lib/format';
import { type AttachFacts, attachPlan, attachProblem, messageInputs } from '../../chat/blockers';
import {
  attachDrafts,
  drawingCount,
  getDraftHostScope,
  type PendingPdf,
  placeEpoch,
  readAttachments,
  readAttachmentsInScope,
  readDraft,
  readPending,
  stopPending,
  subscribeDrafts,
  subscribeDraftText,
  writeAttachments,
  writeAttachmentsInScope,
  writePending,
} from '../../chat/drafts';
import { PLACE } from './place';

/** What the model of the next message takes; each part is null while it is not known. */
export type ModelFacts = Pick<
  AttachFacts,
  'seesImages' | 'windowTokens' | 'family' | 'contextUsed' | 'heldPictures' | 'heldImages'
>;

/** Reads that run, by host: a file picked before a look at another tab still arrives. */
const reading = new Map<string, number>();
const readers = new Set<() => void>();
const subscribeReading = (listener: () => void): (() => void) => {
  readers.add(listener);
  return () => readers.delete(listener);
};
const readingNow = (): number => reading.get(getDraftHostScope()) ?? 0;
function countReading(scope: string, step: number): void {
  reading.set(scope, (reading.get(scope) ?? 0) + step);
  for (const listener of readers) listener();
}

/** Nothing is typed, attached or being read, so a message that did not go can come back to the box. */
export function isBoxFree(scope: string): boolean {
  return (
    getDraftHostScope() === scope &&
    readDraft(PLACE) === '' &&
    readAttachments(PLACE).length + readPending(PLACE).length + readingNow() === 0
  );
}

function chipOf(item: DraftAttachment, seesImages: boolean): AttachmentChipItem {
  const { id, name } = item;
  const problem = seesImages ? undefined : CHAT.attach.chipModel;
  switch (item.kind) {
    case 'pdf':
      return { id, name, kind: 'pdf', bytes: item.bytes, pages: item.sizes.length, thumbnail: item.thumbnail, problem };
    case 'image':
      return {
        id,
        name,
        kind: 'image',
        mediaType: item.mediaType,
        bytes: item.bytes,
        thumbnail: item.dataUrl,
        problem,
      };
    case 'file':
      return { id, name, kind: 'file', bytes: item.bytes };
    case 'path':
      return { id, name, kind: 'file', bytes: item.bytes, path: item.path, problem: CHAT.attach.blockedFileChat };
    case 'folder':
      return { id, name, kind: 'folder', path: item.path, checking: item.checking, problem: THREAD.message.folder };
  }
}

function pendingChip({ id, name, bytes, done, total, thumbnail }: PendingPdf): AttachmentChipItem {
  const pages = total !== null && done === total ? { pages: done } : { drawing: true };
  return { id, name, kind: 'pdf', bytes, ...pages, ...(thumbnail === null ? {} : { thumbnail }) };
}

export interface MessageFiles {
  held: readonly DraftAttachment[];
  /** The files as they are sent. */
  inputs: () => AttachmentInput[];
  /** Why the message cannot go with these files. */
  problem: string | null;
  add: (files: readonly File[], folders?: readonly string[]) => void;
  clearNote: () => void;
  /** The chips above the text. */
  strip: ReactNode;
  /** The button of the tools row, and the file input behind it. */
  button: ReactNode;
}

/** The files of the message box: pictures, text files and PDFs, as in Chat. */
export function useMessageFiles({
  model,
  focusBox,
  announce,
}: {
  model: ModelFacts;
  focusBox: () => void;
  announce: (sentence: string) => void;
}): MessageFiles {
  const text = useSyncExternalStore(subscribeDraftText, () => readDraft(PLACE));
  const held = useSyncExternalStore(subscribeDrafts, () => readAttachments(PLACE));
  const drawing = useSyncExternalStore(subscribeDrafts, () => readPending(PLACE));
  const drawingHere = useSyncExternalStore(subscribeDrafts, () => drawingCount(PLACE));
  const readingHere = useSyncExternalStore(subscribeReading, readingNow);
  const [note, setNote] = useState<string | null>(null);
  const isOpen = useRef(true);
  useEffect(() => {
    isOpen.current = true;
    return () => {
      isOpen.current = false;
    };
  }, []);

  const { seesImages } = model;
  const facts: AttachFacts = {
    ...model,
    mode: 'personal',
    pdfTool: false,
    text,
    files: held,
    reading: readingHere + drawingHere,
  };
  const found = attachProblem(facts);
  // Chat's words lead to a new conversation or to Work, and neither is a way out here.
  const problem = found === CHAT.attach.blockedPdfRoom ? THREAD.message.pdfRoom : found;

  const add = useCallback(
    (files: readonly File[], folders: readonly string[] = []): void => {
      const refused = folders.length === 0 ? [] : [THREAD.message.folder];
      const show = (sentences: readonly string[]): void => {
        const [first] = sentences;
        if (first === undefined || !isOpen.current) return;
        setNote(sentences.length > 1 ? fill(CHAT.attach.more, { text: first, n: sentences.length - 1 }) : first);
      };
      if (files.length === 0) {
        show(refused);
        return;
      }
      const scope = getDraftHostScope();
      const epoch = placeEpoch(PLACE);
      const isHere = (): boolean => getDraftHostScope() === scope;
      const started: string[] = [];
      const watch: PdfWatch = {
        start: (id, name) => {
          const stop = new AbortController();
          const now = Date.now();
          started.push(id);
          if (!isHere()) stop.abort();
          else {
            const first = { done: 0, total: null, bytes: 0, startedAt: now, at: now, thumbnail: null };
            writePending(PLACE, id, { id, name, ...first, stop }, epoch);
          }
          return stop.signal;
        },
        progress: (id, { done, total, bytes, thumbnail }) => {
          const item = isHere() ? readPending(PLACE).find((entry) => entry.id === id) : undefined;
          if (item === undefined) return;
          const next = { done, total, bytes, at: Date.now(), thumbnail: thumbnail ?? item.thumbnail };
          writePending(PLACE, id, { ...item, ...next }, epoch);
        },
        end: (id) => writePending(PLACE, id, null, epoch),
      };
      setNote(null);
      countReading(scope, 1);
      attachDrafts(
        files,
        { mode: 'personal', seesImages, watch },
        {
          read: () => readAttachmentsInScope(scope, PLACE),
          write: (items) => writeAttachmentsInScope(scope, PLACE, items),
        },
      )
        .then(
          (result) => {
            for (const item of result.added) {
              if (item.kind !== 'pdf') continue;
              const n = item.sizes.length;
              announce(fill(n === 1 ? CHAT.attach.pdfReadyOne : CHAT.attach.pdfReady, { name: item.name, n }));
            }
            show([...refused, ...result.refused]);
          },
          () => undefined,
        )
        .finally(() => {
          for (const id of started) writePending(PLACE, id, null, epoch);
          countReading(scope, -1);
        });
    },
    [seesImages, announce],
  );

  const remove = (id: string): void => {
    if (!stopPending(PLACE, id)) {
      writeAttachments(
        PLACE,
        readAttachments(PLACE).filter((item) => item.id !== id),
      );
    }
    setNote(null);
  };

  const waiting = drawing.filter((entry) => !held.some((item) => item.id === entry.id));
  const drawn = drawingNow(waiting);
  const now = useNow(drawn !== undefined);
  const tokens =
    held.length === 0
      ? 0
      : estimateTokens(
          text,
          held.map((item) => draftTokens(item)),
          model.family,
        );
  const isNearFull =
    model.windowTokens !== null && (model.contextUsed ?? 0) + tokens > model.windowTokens * WINDOW_SHARE;
  let caption: { text: string; tone: 'muted' | 'warning' } | undefined;
  if (drawn !== undefined) caption = { text: drawCaption(drawn, now), tone: 'muted' };
  else if (held.length > 0) {
    const words = isNearFull ? CHAT.attach.tokensNearFull : CHAT.attach.tokens;
    caption = { text: fill(words, { n: formatNumber(tokens) }), tone: isNearFull ? 'warning' : 'muted' };
  }
  const progress =
    drawn === undefined
      ? undefined
      : {
          label: fill(CHAT.attach.pdfDrawBar, { name: drawn.name }),
          text: drawCount(drawn.done, drawn.total),
          done: drawn.done,
          total: drawn.total,
        };

  const isFull = held.length + waiting.length >= ATTACH_MAX;
  return {
    held,
    inputs: () => messageInputs(held, attachPlan(facts)),
    problem,
    add,
    clearNote: useCallback(() => setNote(null), []),
    strip: (
      <AttachmentStrip
        items={[...held.map((item) => chipOf(item, seesImages)), ...waiting.map(pendingChip)]}
        onRemove={remove}
        note={note ?? undefined}
        caption={caption}
        progress={progress}
      />
    ),
    button: <PickButton isFull={isFull} seesImages={seesImages} onFiles={add} focusBox={focusBox} />,
  };
}

function PickButton({
  isFull,
  seesImages,
  onFiles,
  focusBox,
}: {
  isFull: boolean;
  seesImages: boolean;
  onFiles: (files: readonly File[]) => void;
  focusBox: () => void;
}): ReactElement {
  const input = useRef<HTMLInputElement | null>(null);
  useEffect(() => {
    const node = input.current;
    // React has no event for a picker that is closed with nothing picked.
    node?.addEventListener('cancel', focusBox);
    return () => node?.removeEventListener('cancel', focusBox);
  }, [focusBox]);
  const why = isFull ? CHAT.attach.noteFull : seesImages ? undefined : CHAT.attach.noteNoImages;
  return (
    <>
      <IconButton
        label={CHAT.attach.row}
        tooltip={why ?? true}
        icon={<Paperclip size={16} strokeWidth={1.75} />}
        disabled={isFull}
        onClick={() => input.current?.click()}
      />
      <input
        ref={input}
        type="file"
        multiple
        className="sr-only"
        tabIndex={-1}
        aria-hidden="true"
        aria-label={CHAT.attach.row}
        onChange={(event) => {
          const picked = Array.from(event.currentTarget.files ?? []);
          event.currentTarget.value = '';
          onFiles(picked);
          focusBox();
        }}
      />
    </>
  );
}
