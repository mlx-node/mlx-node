import { ChevronRight, Sparkle } from 'lucide-react';
import { motion } from 'motion/react';
import { useContext, useId, useLayoutEffect, useRef, useState, type ReactElement } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { cn } from '../../../lib/cn';
import { formatDuration } from '../../../lib/format';
import { CopyButton } from '../../arc/copy-button/copy-button';
import { ChatMarkdown, type LinkRule } from '../chat-markdown/chat-markdown';
import { LiveLabel } from '../live-label/live-label';
import { motionX } from '../motion/motion';
import { useRichMotion } from '../motion/use-entrance';
import { useStaticMotion } from '../motion/use-static-motion';
import { RowLookContext } from '../row-look';
import { SwapText } from '../swap-text/swap-text';
import styles from './reasoning-block.module.css';

export interface ReasoningBlockProps {
  text: string;
  durationMs?: number | null;
  /** Default 'Thinking'. */
  label?: string;
  defaultOpen?: boolean;
  /** The thinking has no end yet and the body is fresh. Default false. */
  live?: boolean;
  /** With live: when the thinking started and when the body arrived; the header shows `for m:ss` = asOfMs − startTs. */
  startTs?: number;
  asOfMs?: number;
  /** With live: length of `text` already shown before this render; the rest fades in. Default text.length. */
  freshFrom?: number;
  /** The link rule of the answers beside this block. Given: the opened body is Markdown; absent: plain text. */
  links?: LinkRule;
  className?: string;
}

const INSTANT = { duration: 0 } as const;
const CLOSED = { height: 0 } as const;
const CLOSED_STYLE = { height: '0px' } as const;
/** The live tail shows the last two lines: it draws only the end of the text, cut at a line start. */
const TAIL_CHARS = 1_200;
const TAIL_STEP = 4_000;

/** Where the drawn tail starts: a line start near the end, else a fixed step so the wrap does not move each paint. */
function tailStart(text: string): number {
  if (text.length <= TAIL_CHARS) return 0;
  const line = text.lastIndexOf('\n', text.length - TAIL_CHARS);
  if (line !== -1 && text.length - line <= TAIL_STEP) return line + 1;
  return Math.max(0, Math.floor((text.length - TAIL_CHARS) / TAIL_STEP) * TAIL_STEP);
}

/** `0:07`, `12:30`; minutes are not capped. */
export function elapsedClock(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  return `${minutes}:${seconds < 10 ? '0' : ''}${seconds}`;
}

/** The text with the part from `freshFrom` on in a span that fades in. */
function FreshText({ text, freshFrom }: { text: string; freshFrom: number | undefined }): ReactElement {
  const cut = freshFrom === undefined ? text.length : Math.min(Math.max(freshFrom, 0), text.length);
  if (cut >= text.length) return <>{text}</>;
  return (
    <>
      {text.slice(0, cut)}
      <span key={cut} className={styles.fresh} data-fresh="">
        {text.slice(cut)}
      </span>
    </>
  );
}

/**
 * Recorded reasoning: a dashed card that opens to the text. While live: shimmering label, time as of the body, a
 * feathered live tail. Flush: a step row with the thinking mark, "Thought for 12s" and the chevron at its end; the open
 * body sits on the title column with a rail, a ring on the rail at each heading, and Copy reasoning under it.
 */
export function ReasoningBlock(props: ReasoningBlockProps): ReactElement {
  const flush = useContext(RowLookContext) === 'flush';
  const staticMotion = useStaticMotion();
  const rich = useRichMotion();
  const bodyId = useId();
  const [open, setOpen] = useState(props.defaultOpen === true);
  const [bodyMounted, setBodyMounted] = useState(open);
  if (open && !bodyMounted) setBodyMounted(true);
  if (!open && bodyMounted && staticMotion) setBodyMounted(false);
  const live = props.live === true;
  // Plain closed clips until the block first goes live or opens; motion clips mounted then start closed, so they still animate.
  const [moving, setMoving] = useState(live || open);
  const [movingAtMount] = useState(moving);
  if (!moving && (live || open)) setMoving(true);
  const clipInitial = movingAtMount ? false : CLOSED;
  const label = props.label ?? 'Thinking';
  const liveTime =
    live && props.startTs !== undefined && props.asOfMs !== undefined && props.startTs > 0
      ? elapsedClock(props.asOfMs - props.startTs)
      : null;
  const doneTime =
    !live && props.durationMs !== undefined && props.durationMs !== null ? formatDuration(props.durationMs) : null;
  const time = liveTime ?? doneTime;
  const tail = live && rich && !open;
  const fresh = rich && live ? props.freshFrom : undefined;
  const tailRef = useRef<HTMLDivElement | null>(null);
  const tailFrom = tail ? tailStart(props.text) : 0;
  const tailHeight = useRef<number | null>(null);

  useLayoutEffect(() => {
    const node = tailRef.current;
    if (node === null) {
      tailHeight.current = null;
      return;
    }
    const height = node.getBoundingClientRect().height;
    const box = node.parentElement;
    if (box !== null) box.toggleAttribute('data-clipped', height > box.clientHeight);
    const previous = tailHeight.current;
    tailHeight.current = height;
    if (previous === null || height <= previous) return;
    node.style.transition = 'none';
    node.style.transform = `translateY(${height - previous}px)`;
    void node.offsetHeight;
    node.style.transition = '';
    node.style.transform = '';
  }, [props.text, tail]);

  return (
    <div
      className={cn(styles.root, props.className)}
      data-state={open ? 'open' : 'closed'}
      data-live={live ? '' : undefined}
      data-look={flush ? 'flush' : undefined}
    >
      <button
        type="button"
        className={styles.header}
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={() => setOpen((v) => !v)}
      >
        {flush ? (
          <Sparkle className={styles.mark} size={14} strokeWidth={1.75} aria-hidden="true" />
        ) : (
          <ChevronRight className={styles.chevron} size={14} strokeWidth={1.75} aria-hidden="true" />
        )}
        <span className={styles.label}>
          <LiveLabel active={live}>{label}</LiveLabel>
        </span>
        <span className={styles.meta}>
          {time !== null ? (
            <>
              {' for '}
              {liveTime !== null ? <SwapText text={liveTime} granularity="char" reserve="4ch" /> : time}
            </>
          ) : null}
        </span>
        {flush ? <ChevronRight className={styles.chevron} size={14} strokeWidth={1.75} aria-hidden="true" /> : null}
      </button>
      {moving ? (
        <motion.div
          className={styles.tailClip}
          aria-hidden="true"
          initial={clipInitial}
          animate={{ height: tail ? 'auto' : 0 }}
          transition={staticMotion ? INSTANT : motionX.spring.expand}
        >
          {tail ? (
            <div className={styles.tail}>
              <div ref={tailRef} className={styles.tailText}>
                <FreshText
                  text={props.text.slice(tailFrom)}
                  freshFrom={fresh === undefined ? undefined : fresh - tailFrom}
                />
              </div>
            </div>
          ) : null}
        </motion.div>
      ) : (
        <div className={styles.tailClip} aria-hidden="true" style={CLOSED_STYLE} />
      )}
      {moving ? (
        <motion.div
          id={bodyId}
          className={styles.bodyClip}
          initial={clipInitial}
          animate={{ height: open ? 'auto' : 0 }}
          transition={staticMotion ? INSTANT : motionX.spring.expand}
          hidden={!open && !bodyMounted}
          onAnimationComplete={() => {
            if (!open) setBodyMounted(false);
          }}
        >
          {bodyMounted ? (
            <div
              className={styles.body}
              data-enter={staticMotion || !open ? undefined : ''}
              data-markdown={props.links !== undefined ? '' : undefined}
            >
              {props.links !== undefined ? (
                <ChatMarkdown
                  className={styles.markdown}
                  text={props.text}
                  streaming={live}
                  links={props.links}
                  images="alt"
                />
              ) : (
                <FreshText text={props.text} freshFrom={fresh} />
              )}
              {flush && open ? (
                <div className={styles.foot}>
                  <CopyButton value={props.text} label={CHAT.copyReasoning} iconOnly variant="plain" />
                </div>
              ) : null}
            </div>
          ) : null}
        </motion.div>
      ) : (
        <div id={bodyId} className={styles.bodyClip} hidden style={CLOSED_STYLE} />
      )}
    </div>
  );
}
