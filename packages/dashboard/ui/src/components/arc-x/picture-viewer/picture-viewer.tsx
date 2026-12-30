import * as DialogPrimitive from '@radix-ui/react-dialog';
import {
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Copy,
  Image,
  ImageOff,
  Maximize,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { motion } from 'motion/react';
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactElement } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { isCopyKey, menuCopyWanted, noteKeyCopy, selectionInside } from '../../../lib/copy-image';
import { IMAGES } from '../../../lib/images/strings';
import { motionTokens } from '../../arc/motion-tokens';
import { IconButton } from '../icon-button/icon-button';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './picture-viewer.module.css';

/** One picture of the viewer: its blob URL once read, else where its read stands. */
export interface ViewerPicture {
  key: number;
  url: string | null;
  state: 'loading' | 'ready' | 'gone' | 'too-big' | 'not-shown';
  /** Names the source: the app does not know what a picture shows. */
  alt: string;
  /** The header line: the file, and the page of a PDF. */
  title: string;
  /** The thumbnail's name: "Open page 5", "Open picture 1 of 3". */
  open: string;
  /** Said in place of a picture that is not ready; else the sentence of its state. */
  note?: string;
  /** false: read, but the page cannot copy it (it does not decode, or the window has no `ClipboardItem`). */
  copyable?: boolean;
}

export interface PictureViewerProps {
  open: boolean;
  pictures: readonly ViewerPicture[];
  index: number;
  onIndex: (index: number) => void;
  /** Close, Esc or a press outside. */
  onClose: () => void;
  /** Where focus goes when the viewer closes on the picture at `index`; null: Radix's own. */
  returnFocus?: (index: number) => HTMLElement | null;
  /**
   * Copies the picture at `index`, called inside the click or key event. With it, the bar has a Copy image button
   * and ⌘C (Ctrl+C off macOS) copies while the viewer is open.
   */
  onCopy?: (index: number) => Promise<void>;
  /** Takes the picture at `index` to the Images page. With it, the bar has an Open in Images button. */
  onOpenInImages?: (index: number) => void;
}

type CopyState = 'idle' | 'busy' | 'copied' | 'failed';

/** A write slower than this shows the muted Copy icon until it ends. */
const COPY_BUSY_MS = 150;
/** How long Copied or Failed stays. */
const COPY_HOLD_MS = 1_900;
const drawEase = [...motionTokens.ease.standard] as [number, number, number, number];

/** The success tick draws itself in one short stroke. */
function DrawnCheck({ reduced }: { reduced: boolean }): ReactElement {
  return (
    <svg
      width={16}
      height={16}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.75}
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <motion.path
        d="M4 12l5 5L20 6"
        initial={reduced ? false : { pathLength: 0, pathSpacing: 1 }}
        animate={{ pathLength: 1, pathSpacing: 1 }}
        transition={{ duration: motionTokens.duration.standard, ease: drawEase }}
      />
    </svg>
  );
}

function copyIcon(state: CopyState, reduced: boolean): ReactElement {
  const icon =
    state === 'copied' ? (
      <DrawnCheck reduced={reduced} />
    ) : state === 'failed' ? (
      <CircleAlert size={16} strokeWidth={1.75} />
    ) : (
      <Copy size={16} strokeWidth={1.75} />
    );
  return (
    <span className={styles.copyIcon} data-state={state} aria-hidden="true">
      {icon}
    </span>
  );
}

/** Zoom steps; 1 fits the picture in the window. */
const ZOOMS = [1, 1.5, 2, 3, 4] as const;

function stateText(state: ViewerPicture['state']): string {
  const p = CHAT.pictures;
  if (state === 'loading') return p.loading;
  if (state === 'too-big') return p.tooBig;
  if (state === 'not-shown') return p.notShown;
  return p.gone;
}

/**
 * A full-window viewer for the pictures of one tool call: arrows (and ← →) move, + − 0 zoom, Esc closes, focus starts
 * on Close and stays inside. A polite counter says where it is. The fallback for Arc Pro `lightbox-gallery`.
 */
export function PictureViewer(props: PictureViewerProps): ReactElement {
  const p = CHAT.pictures;
  const a = CHAT.attach;
  const reduced = useStaticMotion();
  const close = useRef<HTMLButtonElement>(null);
  const [zoom, setZoom] = useState(0);
  const [fit, setFit] = useState<{ width: number; height: number } | null>(null);
  const [shownIndex, setShownIndex] = useState(props.index);
  if (shownIndex !== props.index) {
    setShownIndex(props.index);
    setZoom(0);
    setFit(null);
  }
  const total = props.pictures.length;
  const index = Math.min(Math.max(props.index, 0), Math.max(total - 1, 0));
  const current = props.pictures[index];
  const scale = ZOOMS[zoom]!;
  const move = (step: number): void => {
    const next = index + step;
    if (next >= 0 && next < total) props.onIndex(next);
  };
  const zoomBy = (step: number): void => {
    if (current?.url == null) return;
    setZoom((value) => Math.min(Math.max(value + step, 0), ZOOMS.length - 1));
  };

  const onCopy = props.onCopy;
  const canCopy = onCopy !== undefined && current?.url != null && current.copyable !== false;
  // Feedback belongs to one picture and one state: a change of either drops it and its timers.
  const copyFor = `${props.open}:${index}:${canCopy}`;
  const [copy, setCopy] = useState<{ state: CopyState; for: string }>({ state: 'idle', for: '' });
  const copyState: CopyState = copy.for === copyFor ? copy.state : 'idle';
  const copyRun = useRef(0);
  const copyTimers = useRef<number[]>([]);
  useEffect(
    () => () => {
      copyRun.current += 1;
      for (const timer of copyTimers.current) window.clearTimeout(timer);
      copyTimers.current = [];
    },
    [copyFor],
  );
  const [said, setSaid] = useState('');
  const say = (text: string): void => {
    setSaid('');
    requestAnimationFrame(() => setSaid(text));
  };
  const startCopy = (): void => {
    if (onCopy === undefined || current === undefined) return;
    if (!canCopy) {
      say(current.state === 'loading' ? a.copyStillLoading : a.copyOff);
      return;
    }
    const run = ++copyRun.current;
    const shown = copyFor;
    const busy = window.setTimeout(() => {
      if (copyRun.current === run) setCopy({ state: 'busy', for: shown });
    }, COPY_BUSY_MS);
    copyTimers.current.push(busy);
    const settle = (state: 'copied' | 'failed'): void => {
      window.clearTimeout(busy);
      if (copyRun.current !== run) return;
      setCopy({ state, for: shown });
      say(state === 'copied' ? a.copiedSpoken : a.copyFailedSpoken);
      const hold = window.setTimeout(() => {
        if (copyRun.current === run) setCopy({ state: 'idle', for: shown });
      }, COPY_HOLD_MS);
      copyTimers.current.push(hold);
    };
    onCopy(index).then(
      () => settle('copied'),
      () => settle('failed'),
    );
  };
  const latestCopy = useRef(startCopy);
  useLayoutEffect(() => {
    latestCopy.current = startCopy;
  });
  const copies = onCopy !== undefined;
  // The Edit menu's Copy, when it takes the key before the page does.
  useEffect(() => {
    if (!props.open || !copies) return;
    const onDocumentCopy = (): void => {
      if (menuCopyWanted()) latestCopy.current();
    };
    document.addEventListener('copy', onDocumentCopy);
    return () => document.removeEventListener('copy', onDocumentCopy);
  }, [props.open, copies]);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (copies && isCopyKey(event)) {
      if (selectionInside(event.currentTarget)) return;
      event.preventDefault();
      noteKeyCopy();
      startCopy();
      return;
    }
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const keys: Record<string, () => void> = {
      ArrowLeft: () => move(-1),
      ArrowRight: () => move(1),
      '+': () => zoomBy(1),
      '=': () => zoomBy(1),
      '-': () => zoomBy(-1),
      '0': () => setZoom(0),
    };
    const run = keys[event.key];
    if (run === undefined) return;
    event.preventDefault();
    run();
  };

  return (
    <DialogPrimitive.Root
      open={props.open}
      onOpenChange={(open) => {
        if (!open) props.onClose();
      }}
    >
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className={styles.overlay} />
        <DialogPrimitive.Content
          className={styles.content}
          aria-modal="true"
          aria-describedby={undefined}
          onKeyDown={onKeyDown}
          onOpenAutoFocus={(event) => {
            event.preventDefault();
            close.current?.focus();
          }}
          onCloseAutoFocus={(event) => {
            const target = props.returnFocus?.(index) ?? null;
            if (target === null || !target.isConnected) return;
            event.preventDefault();
            target.focus({ preventScroll: true });
          }}
        >
          <DialogPrimitive.Title className={styles.srOnly}>{p.viewer}</DialogPrimitive.Title>
          <div className={styles.bar}>
            <p className={styles.title}>{current?.title ?? ''}</p>
            <span className={styles.count} aria-live="polite" aria-atomic="true">
              {total > 0 ? fill(p.count, { n: index + 1, total }) : ''}
            </span>
            <IconButton
              label={p.zoomOut}
              icon={<ZoomOut size={16} strokeWidth={1.75} />}
              disabled={zoom === 0}
              onClick={() => zoomBy(-1)}
            />
            <IconButton
              label={p.zoomIn}
              icon={<ZoomIn size={16} strokeWidth={1.75} />}
              disabled={zoom === ZOOMS.length - 1 || current?.url == null}
              onClick={() => zoomBy(1)}
            />
            <IconButton
              label={p.zoomReset}
              icon={<Maximize size={16} strokeWidth={1.75} />}
              disabled={zoom === 0}
              onClick={() => setZoom(0)}
            />
            {props.onOpenInImages === undefined ? null : (
              <IconButton
                label={IMAGES.chat.open}
                icon={<Image size={16} strokeWidth={1.75} />}
                disabled={current?.url == null}
                onClick={() => {
                  props.onClose();
                  props.onOpenInImages?.(index);
                }}
              />
            )}
            {copies ? (
              <IconButton
                label={a.copyImage}
                icon={copyIcon(copyState, reduced)}
                className={styles.copy}
                aria-disabled={canCopy ? undefined : true}
                data-copy-state={copyState}
                onClick={() => startCopy()}
              />
            ) : null}
            <DialogPrimitive.Close asChild>
              <IconButton ref={close} label={p.close} icon={<X size={16} strokeWidth={1.75} />} tooltip={false} />
            </DialogPrimitive.Close>
          </div>
          <div className={styles.stage}>
            <IconButton
              label={p.prev}
              icon={<ChevronLeft size={20} strokeWidth={1.75} />}
              size="md"
              disabled={index === 0}
              onClick={() => move(-1)}
            />
            <div className={styles.frame} data-zoomed={zoom > 0 ? '' : undefined}>
              {current?.url != null ? (
                <img
                  key={current.key}
                  className={styles.picture}
                  src={current.url}
                  alt={current.alt}
                  draggable={false}
                  style={
                    zoom > 0 && fit !== null
                      ? { width: fit.width * scale, height: fit.height * scale, maxWidth: 'none', maxHeight: 'none' }
                      : undefined
                  }
                  onLoad={(event) => {
                    const img = event.currentTarget;
                    if (zoom === 0) setFit({ width: img.clientWidth, height: img.clientHeight });
                  }}
                />
              ) : current !== undefined ? (
                <div className={styles.missing}>
                  {current.state === 'loading' ? null : <ImageOff size={20} strokeWidth={1.75} aria-hidden="true" />}
                  <span>{current.note ?? stateText(current.state)}</span>
                </div>
              ) : null}
            </div>
            <IconButton
              label={p.next}
              icon={<ChevronRight size={20} strokeWidth={1.75} />}
              size="md"
              disabled={index >= total - 1}
              onClick={() => move(1)}
            />
          </div>
          {total > 1 ? (
            <div className={styles.thumbs}>
              {props.pictures.map((picture, i) => (
                <button
                  key={picture.key}
                  type="button"
                  className={styles.thumb}
                  aria-label={picture.open}
                  aria-current={i === index ? 'true' : undefined}
                  onClick={() => props.onIndex(i)}
                >
                  {picture.url !== null ? <img src={picture.url} alt="" draggable={false} /> : null}
                </button>
              ))}
            </div>
          ) : null}
          {copies ? (
            <span className={styles.srOnly} role="status" aria-live="polite">
              {said}
            </span>
          ) : null}
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
