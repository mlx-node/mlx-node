// Adapted from the Arc Pro component undo-toast (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Check } from 'lucide-react';
import { AnimatePresence, animate, motion, useMotionValue, type MotionValue } from 'motion/react';
import {
  useEffect,
  useEffectEvent,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type FocusEvent,
  type ReactElement,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';

import { isMacPlatform } from '../../../lib/platform';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { NumberValue } from '../number-value/number-value';
import { SwapText } from '../swap-text/swap-text';
import styles from './undo-toast.module.css';

/** Something that was just deleted and can come back. */
export interface UndoEntry {
  key: string;
  /** A key of `kinds`. */
  kind: string;
}

/** The words for one kind of thing: `{ one: 'note', many: 'notes', done: 'deleted' }`. */
export interface UndoKind {
  one: string;
  many: string;
  done: string;
  /** `done` for several, where it is another form: "come". */
  doneMany?: string;
  /** What is true after Undo, a whole sentence. Default "Note restored". */
  undone?: { one: string; many: string };
}

export interface UndoToastProps<E extends UndoEntry = UndoEntry> {
  /** What Undo brings back now, oldest first. The caller adds to it with each delete. Empty: no toast. */
  entries: readonly E[];
  kinds: Readonly<Record<string, UndoKind>>;
  /** Brings all of them back. A rejection keeps the toast and its Undo, with a new count-down. */
  onUndo: (entries: readonly E[]) => Promise<void>;
  /** They leave the toast: brought back, out of time, or closed with Escape. The caller takes them out of `entries`. */
  onClose: (entries: readonly E[]) => void;
  /** Milliseconds; it starts again with each entry. Default 6000. */
  duration?: number;
  /** 'window' (default): over the page, at the bottom of the window. 'container': at the bottom of the positioned parent. */
  placement?: 'window' | 'container';
  /** Cmd+Z or Ctrl+Z brings them back while no text field has the focus. Default true. */
  shortcut?: boolean;
}

const WORDS = {
  group: 'Undo',
  undo: 'Undo',
  restoring: 'Restoring…',
  failed: 'Could not undo. Try again.',
  restored: 'restored',
  things: 'items',
  hint: (keys: string) => (keys === '' ? 'Use the Undo button to undo.' : `Press ${keys} or the Undo button to undo.`),
} as const;

const TICK_MS = 100;
/** A fast undo never flashes "Restoring…". */
const BUSY_AFTER_MS = 250;
const RESTORED_MS = 2_000;

interface Message {
  /** A new key crossfades the text. */
  key: string;
  count?: number;
  text: string;
}

const capital = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

/** `Note deleted`, `3 notes deleted`, `1 note, 2 routines deleted`. */
function describe(entries: readonly UndoEntry[], kinds: Readonly<Record<string, UndoKind>>): Message {
  const counts = new Map<string, number>();
  for (const { kind } of entries) counts.set(kind, (counts.get(kind) ?? 0) + 1);
  const groups = [...counts].map(([kind, count]) => ({
    kind,
    count,
    words: kinds[kind] ?? { one: 'item', many: 'items', done: 'deleted' },
  }));
  const [first] = groups;
  if (first === undefined) return { key: 'none', text: '' };
  if (groups.length === 1) {
    const { kind, count, words } = first;
    if (count === 1) return { key: `one:${kind}`, text: `${capital(words.one)} ${words.done}` };
    return { key: `many:${kind}`, count, text: `${words.many} ${words.doneMany ?? words.done}` };
  }
  const same = groups.every(({ words }) => words.done === first.words.done);
  const parts = groups.map(({ count, words }) => {
    const done = count === 1 ? words.done : (words.doneMany ?? words.done);
    return `${count} ${count === 1 ? words.one : words.many}${same ? '' : ` ${done}`}`;
  });
  const text = same ? `${parts.join(', ')} ${first.words.doneMany ?? first.words.done}` : parts.join(', ');
  return { key: `mixed:${text}`, text };
}

function describeRestored(entries: readonly UndoEntry[], kinds: Readonly<Record<string, UndoKind>>): Message {
  const kind = entries[0]?.kind ?? '';
  const words = entries.every((entry) => entry.kind === kind) ? kinds[kind] : undefined;
  const sentence = words?.undone ?? kinds[kind]?.undone;
  if (sentence !== undefined) return { key: 'restored', text: entries.length === 1 ? sentence.one : sentence.many };
  if (entries.length === 1) return { key: 'restored', text: `${capital(words?.one ?? 'item')} ${WORDS.restored}` };
  return { key: 'restored', count: entries.length, text: `${words?.many ?? WORDS.things} ${WORDS.restored}` };
}

const isTyping = (target: EventTarget | null): boolean =>
  target instanceof Element && target.closest('input, textarea, select, [contenteditable]') !== null;

/**
 * The one toast for things that were just deleted: a ring that drains with the time left, and Undo. Several deletes share
 * it: the count rolls and the ring fills again. The pointer, the focus and a hidden window stop the clock.
 */
export function UndoToast<E extends UndoEntry>(props: UndoToastProps<E>): ReactElement | null {
  const { entries, kinds, duration = 6_000, placement = 'window', shortcut = true } = props;
  const still = useStaticMotion();
  const statusId = useId();
  /** On their way back. Entries that arrive meanwhile wait for their own count-down. */
  const [taken, setTaken] = useState<readonly E[] | null>(null);
  const [slow, setSlow] = useState(false);
  const [failed, setFailed] = useState(false);
  const [restored, setRestored] = useState<readonly E[] | null>(null);
  const [seconds, setSeconds] = useState(() => Math.ceil(duration / 1000));
  const toast = useRef<HTMLDivElement>(null);
  const cameFrom = useRef<HTMLElement | null>(null);

  const pending = taken === null && entries.length > 0;
  if (pending && restored !== null) setRestored(null);
  if (failed && entries.length === 0) setFailed(false);

  const left = useRef(duration);
  const seen = useRef<ReadonlySet<string>>(new Set());
  const paused = useRef(new Set<string>());
  const ring = useRef<ReturnType<typeof animate> | null>(null);
  const progress = useMotionValue(1);
  const bump = useMotionValue(1);

  /** The ring is only a picture of `left`; the clock below decides. */
  const drawRing = (refill: boolean): void => {
    ring.current?.stop();
    ring.current = null;
    if (still) {
      progress.set(Math.ceil(left.current / 1000) / Math.ceil(duration / 1000));
      return;
    }
    const drain = (): void => {
      ring.current = animate(progress, 0, { duration: Math.max(0.01, left.current / 1000), ease: 'linear' });
      if (paused.current.size > 0) ring.current.pause();
    };
    if (refill && progress.get() < 0.98) {
      ring.current = animate(progress, 1, { ...motionX.spring.reshape, onComplete: drain });
      return;
    }
    progress.set(left.current / duration);
    drain();
  };

  const refill = (first: boolean): void => {
    left.current = duration;
    setSeconds(Math.ceil(duration / 1000));
    drawRing(!first);
  };

  // A new entry gives all of them the whole time again.
  const keys = entries.map((entry) => entry.key).join('\n');
  const onEntries = useEffectEvent(() => {
    // One that arrives while others are on their way back is new once they are.
    if (taken !== null) return;
    const before = seen.current;
    seen.current = new Set(entries.map((entry) => entry.key));
    if (entries.every((entry) => before.has(entry.key))) return;
    setFailed(false);
    refill(before.size === 0);
    if (before.size > 0 && !still) animate(bump, 1, { ...motionX.spring.expand, velocity: 0.9 });
  });
  useLayoutEffect(() => onEntries(), [keys, pending]);

  const close = (): void => {
    giveFocusBack();
    props.onClose(entries);
  };

  const onTick = useEffectEvent((step: number): boolean => {
    if (paused.current.size > 0) return true;
    left.current = Math.max(0, left.current - step);
    setSeconds(Math.max(1, Math.ceil(left.current / 1000)));
    if (still) drawRing(false);
    if (left.current > 0) return true;
    close();
    return false;
  });
  useEffect(() => {
    if (!pending) return;
    let last = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now();
      // A computer that slept does not eat the time.
      const step = Math.min(now - last, 1_000);
      last = now;
      if (!onTick(step)) window.clearInterval(timer);
    }, TICK_MS);
    return () => window.clearInterval(timer);
  }, [pending, keys]);

  const pause = (reason: string): void => {
    paused.current.add(reason);
    ring.current?.pause();
  };
  const resume = (reason: string): void => {
    paused.current.delete(reason);
    if (paused.current.size === 0 && pending) ring.current?.play();
  };

  const onVisibility = useEffectEvent(() => (document.hidden ? pause('hidden') : resume('hidden')));
  useEffect(() => {
    onVisibility();
    const listener = (): void => onVisibility();
    document.addEventListener('visibilitychange', listener);
    return () => document.removeEventListener('visibilitychange', listener);
  }, []);

  useEffect(() => () => ring.current?.stop(), []);

  useEffect(() => {
    if (taken === null) return;
    const timer = window.setTimeout(() => setSlow(true), BUSY_AFTER_MS);
    return () => {
      window.clearTimeout(timer);
      setSlow(false);
    };
  }, [taken]);

  useEffect(() => {
    if (restored === null) return;
    const timer = window.setTimeout(() => setRestored(null), RESTORED_MS);
    return () => window.clearTimeout(timer);
  }, [restored]);

  /** The Undo button, or the whole toast, is about to go. */
  const giveFocusBack = (): void => {
    // The pointer and the focus may never say goodbye to a toast that is gone.
    paused.current.delete('pointer');
    paused.current.delete('focus');
    if (toast.current?.contains(document.activeElement) !== true) return;
    const target = cameFrom.current?.isConnected === true ? cameFrom.current : null;
    (target ?? document.querySelector<HTMLElement>('[data-scroll-root]'))?.focus({ preventScroll: true });
  };

  const undo = (): void => {
    if (!pending) return;
    const batch = entries;
    ring.current?.pause();
    setFailed(false);
    setTaken(batch);
    props.onUndo(batch).then(
      () => {
        giveFocusBack();
        setTaken(null);
        setRestored(batch);
        props.onClose(batch);
      },
      () => {
        setTaken(null);
        setFailed(true);
        refill(false);
      },
    );
  };

  const onHotkey = useEffectEvent((event: KeyboardEvent) => {
    if (event.key.toLowerCase() !== 'z' || event.shiftKey || event.altKey || !(event.metaKey || event.ctrlKey)) return;
    if (event.defaultPrevented || isTyping(event.target)) return;
    event.preventDefault();
    undo();
  });
  useEffect(() => {
    if (!shortcut || !pending) return;
    const listener = (event: KeyboardEvent): void => onHotkey(event);
    window.addEventListener('keydown', listener);
    return () => window.removeEventListener('keydown', listener);
  }, [shortcut, pending]);

  const mac = isMacPlatform();
  const shown = taken ?? (entries.length > 0 ? entries : null);
  const face = shown === null ? (restored === null ? null : 'restored') : slow && taken !== null ? 'busy' : 'ring';
  const message: Message =
    face === 'busy'
      ? { key: 'busy', text: WORDS.restoring }
      : shown === null
        ? describeRestored(restored ?? [], kinds)
        : failed
          ? { key: 'failed', text: WORDS.failed }
          : describe(shown, kinds);
  const words = message.count === undefined ? message.text : `${message.count} ${message.text}`;
  const hint = pending ? ` ${WORDS.hint(!shortcut ? '' : mac ? 'Command Z' : 'Control Z')}` : '';

  const faces: Record<'ring' | 'busy' | 'restored', ReactNode> = {
    ring: <CountDown progress={progress} seconds={seconds} />,
    busy: <span className={styles.spinner} />,
    restored: <Check size={16} strokeWidth={2} />,
  };

  const layer = (
    <div className={styles.layer} data-placement={placement}>
      <div id={statusId} className={styles.srOnly} role="status" aria-atomic="true">
        {face === null ? '' : `${words}${pending && !words.endsWith('.') ? '.' : ''}${hint}`}
      </div>
      <AnimatePresence>
        {face === null ? null : (
          <motion.div
            key="toast"
            className={styles.shell}
            initial={still ? { opacity: 0 } : { opacity: 0, y: 18, scale: 0.94 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{
              ...(still ? { opacity: 0 } : { opacity: 0, y: 12, scale: 0.96 }),
              transition: { duration: still ? 0 : motionTokens.duration.exit, ease: [...motionTokens.ease.exit] },
            }}
            transition={still ? { duration: 0 } : motionX.spring.morph}
          >
            <motion.div
              ref={toast}
              className={styles.toast}
              style={{ scale: bump }}
              role="group"
              aria-label={WORDS.group}
              aria-describedby={statusId}
              onPointerEnter={(event) => {
                if (event.pointerType !== 'touch') pause('pointer');
              }}
              onPointerLeave={() => resume('pointer')}
              onFocus={(event: FocusEvent<HTMLDivElement>) => {
                pause('focus');
                const { relatedTarget } = event;
                if (relatedTarget instanceof HTMLElement && !event.currentTarget.contains(relatedTarget))
                  cameFrom.current = relatedTarget;
              }}
              onBlur={(event: FocusEvent<HTMLDivElement>) => {
                if (!event.currentTarget.contains(event.relatedTarget)) resume('focus');
              }}
              onKeyDown={(event) => {
                if (event.key !== 'Escape' || !pending) return;
                event.stopPropagation();
                close();
              }}
            >
              <span className={styles.lead} aria-hidden="true">
                <AnimatePresence initial={false}>
                  <motion.span
                    key={face}
                    className={styles.leadFace}
                    data-face={face}
                    initial={still ? { opacity: 0 } : { opacity: 0, scale: 0.5, rotate: face === 'restored' ? -45 : 0 }}
                    animate={{ opacity: 1, scale: 1, rotate: 0 }}
                    exit={still ? { opacity: 0 } : { opacity: 0, scale: 0.5 }}
                    transition={still ? { duration: 0 } : motionX.spring.expand}
                  >
                    {faces[face]}
                  </motion.span>
                </AnimatePresence>
              </span>

              <span className={styles.message} aria-hidden="true">
                <AnimatePresence initial={false}>
                  <motion.span
                    key={message.key}
                    className={styles.messageFace}
                    initial={still ? { opacity: 0 } : { opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={still ? { opacity: 0 } : { opacity: 0, y: -8 }}
                    transition={still ? { duration: 0 } : motionX.spring.expand}
                  >
                    {message.count === undefined ? null : (
                      <>
                        <NumberValue text={String(message.count)} countUp={false} />{' '}
                      </>
                    )}
                    {message.text}
                  </motion.span>
                </AnimatePresence>
              </span>

              <AnimatePresence initial={false}>
                {face === 'restored' ? null : (
                  <motion.button
                    key="undo"
                    type="button"
                    className={styles.undo}
                    aria-disabled={taken === null ? undefined : true}
                    aria-keyshortcuts={shortcut ? (mac ? 'Meta+Z' : 'Control+Z') : undefined}
                    initial={still ? { opacity: 0 } : { opacity: 0, scale: 0.9 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={still ? { opacity: 0 } : { opacity: 0, scale: 0.9 }}
                    transition={still ? { duration: 0 } : motionX.spring.expand}
                    whileTap={still || taken !== null ? undefined : { scale: 0.97 }}
                    onClick={undo}
                  >
                    {WORDS.undo}
                    {shortcut ? (
                      <kbd className={styles.kbd} aria-hidden="true">
                        {mac ? '⌘Z' : 'Ctrl Z'}
                      </kbd>
                    ) : null}
                  </motion.button>
                )}
              </AnimatePresence>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
  return placement === 'window' ? createPortal(layer, document.body) : layer;
}

/** A ring that drains with the time left, with the whole seconds inside. */
function CountDown({ progress, seconds }: { progress: MotionValue<number>; seconds: number }): ReactElement {
  return (
    <span className={styles.countDown}>
      <svg viewBox="0 0 24 24" className={styles.ring}>
        <circle cx="12" cy="12" r="10" className={styles.ringTrack} />
        <motion.circle cx="12" cy="12" r="10" className={styles.ringFill} style={{ pathLength: progress }} />
      </svg>
      <span className={styles.seconds}>
        <SwapText text={String(seconds)} granularity="char" />
      </span>
    </span>
  );
}
