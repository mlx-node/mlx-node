import { ArrowDownToLine, Check, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useLayoutEffect, useRef, useState, type ReactElement, type ReactNode, type RefObject } from 'react';

import { motionTokens } from '../../arc/motion-tokens';
import { Popover, PopoverContent, PopoverTrigger } from '../../arc/popover/popover';
import { Tooltip } from '../../arc/tooltip/tooltip';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './update-card.module.css';

/** progress: a download runs. ready: it is installed on restart. out: a newer version can be fetched by hand. */
export type UpdateCardTone = 'progress' | 'ready' | 'out';

export interface UpdateCardContent {
  tone: UpdateCardTone;
  /** 0 to 1, the ring's arc. */
  progress: number;
  /** The words in the ring while `tone` is progress, such as "42". */
  ringText: string;
  title: string;
  meta: string;
  /** The folded label, such as "Update ready". */
  pill: string;
}

export interface UpdateCardProps {
  content: UpdateCardContent;
  /** The region's name. */
  label: string;
  /** Under the copy: one Button, or the ConfirmPopover of one. None while a download runs. */
  action?: ReactNode;
  /** A quiet link under the action. */
  link?: { href: string; text: string; label: string };
  /** The × that folds the card into the pill. */
  hideLabel: string;
  /** The pill's name while folded: the pill text plus what a click does. */
  pillLabel: string;
  /** The pill's tooltip, such as when it installs anyway. */
  pillNote?: string;
  /** Said once the card folds. */
  hiddenNotice: string;
  collapsed: boolean;
  onCollapsedChange: (collapsed: boolean) => void;
  /** Focused when the pill opens the card again. */
  actionRef?: RefObject<HTMLElement | null>;
}

const ease = [...motionTokens.ease.standard] as [number, number, number, number];

/**
 * The app's update, at the foot of the sidebar: a ring with the download or a check, two lines of copy, the action, and a
 * × that folds the card into a pill until the app restarts. Adapted from the Arc Pro component trial-banner (`card` and
 * `pill` variants).
 */
export function UpdateCard(props: UpdateCardProps): ReactElement {
  const still = useStaticMotion();
  const pillRef = useRef<HTMLButtonElement>(null);
  const focusAfter = useRef<'pill' | 'action' | null>(null);
  const [notice, setNotice] = useState('');
  const { content, collapsed } = props;

  // A ref, not an effect: the mode="wait" swap mounts the new view only after the old one has left.
  const focusOnMount = (node: HTMLDivElement | null): void => {
    const target = focusAfter.current;
    if (node === null || target === null || (target === 'pill') !== collapsed) return;
    focusAfter.current = null;
    if (target === 'pill') pillRef.current?.focus();
    else (props.actionRef?.current ?? node.querySelector<HTMLElement>('[data-card-actions] button'))?.focus();
  };

  const hide = (): void => {
    focusAfter.current = 'pill';
    setNotice(props.hiddenNotice);
    props.onCollapsedChange(true);
  };
  const show = (): void => {
    focusAfter.current = 'action';
    setNotice('');
    props.onCollapsedChange(false);
  };

  let view: ReactNode;
  if (collapsed) {
    const pill = (
      <button
        ref={pillRef}
        type="button"
        className={styles.pill}
        data-tone={content.tone}
        aria-label={props.pillLabel}
        onClick={show}
      >
        <Swap id={content.tone === 'progress' ? 'ring' : content.tone} still={still} className={styles.pillLead}>
          <Lead content={content} size={16} stroke={2} still={still} centered={false} />
        </Swap>
        <MorphText text={content.pill} still={still} />
      </button>
    );
    view =
      props.pillNote === undefined ? (
        pill
      ) : (
        <Tooltip content={props.pillNote} side="right">
          {pill}
        </Tooltip>
      );
  } else {
    view = (
      <section aria-label={props.label}>
        <CardBody
          content={content}
          still={still}
          action={props.action}
          link={props.link}
          controls={
            <button type="button" className={styles.iconButton} aria-label={props.hideLabel} onClick={hide}>
              <X size={16} strokeWidth={1.8} aria-hidden="true" />
            </button>
          }
        />
      </section>
    );
  }

  return (
    <div className={styles.root} data-view={collapsed ? 'pill' : 'card'}>
      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={collapsed ? 'pill' : 'card'}
          ref={focusOnMount}
          className={styles.view}
          initial={still ? false : { opacity: 0 }}
          animate={{ opacity: 1, transition: { duration: still ? 0 : motionTokens.duration.fast, ease } }}
          exit={{ opacity: 0, transition: { duration: still ? 0 : motionTokens.duration.instant, ease } }}
        >
          {view}
        </motion.div>
      </AnimatePresence>
      <span className={styles.srOnly} role="status" aria-live="polite">
        {notice}
      </span>
    </div>
  );
}

export interface UpdateRailProps {
  content: UpdateCardContent;
  label: string;
  /** The icon button's name. */
  openLabel: string;
  action?: ReactNode;
  link?: { href: string; text: string; label: string };
  closeLabel: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

/** The sidebar rail's form: an icon with a dot that opens the same card in a popover. */
export function UpdateRail(props: UpdateRailProps): ReactElement {
  const still = useStaticMotion();
  const { content } = props;
  return (
    <Popover open={props.open} onOpenChange={props.onOpenChange}>
      <Tooltip content={`${props.openLabel} · ${content.pill}`} side="right">
        <PopoverTrigger
          className={styles.railButton}
          data-tone={content.tone}
          aria-label={`${props.openLabel}: ${content.pill}`}
        >
          <Lead content={content} size={16} stroke={2} still={still} centered={false} />
          <span className={styles.railDot} data-tone={content.tone} aria-hidden="true" />
        </PopoverTrigger>
      </Tooltip>
      <PopoverContent side="right" align="end" sideOffset={8} className={styles.popover} aria-label={props.label}>
        <CardBody
          content={content}
          still={still}
          floating
          action={props.action}
          link={props.link}
          controls={
            <button
              type="button"
              className={styles.iconButton}
              aria-label={props.closeLabel}
              onClick={() => props.onOpenChange(false)}
            >
              <X size={16} strokeWidth={1.8} aria-hidden="true" />
            </button>
          }
        />
      </PopoverContent>
    </Popover>
  );
}

function CardBody({
  content,
  still,
  action,
  link,
  controls,
  floating = false,
}: {
  content: UpdateCardContent;
  still: boolean;
  action?: ReactNode;
  link?: { href: string; text: string; label: string };
  controls: ReactNode;
  floating?: boolean;
}): ReactElement {
  const inner = useRef<HTMLDivElement>(null);
  const height = useMeasuredHeight(inner);
  return (
    <motion.div
      className={styles.card}
      data-tone={content.tone}
      data-floating={floating ? '' : undefined}
      initial={false}
      animate={{ height: height ?? 'auto' }}
      transition={still ? { duration: 0 } : motionX.spring.expand}
    >
      <div ref={inner} className={styles.cardInner}>
        <div className={styles.cardHead}>
          <Lead content={content} size={32} stroke={2.5} still={still} centered />
          <span className={styles.icons}>{controls}</span>
        </div>
        <Swap id={content.title} still={still} className={styles.cardTitle}>
          <span className={styles.truncate}>{content.title}</span>
        </Swap>
        <Swap id={content.meta} still={still} className={styles.cardMeta}>
          <span className={styles.truncate}>{content.meta}</span>
        </Swap>
        {action === undefined && link === undefined ? null : (
          <div className={styles.cardActions} data-card-actions="">
            {action}
            {link === undefined ? null : (
              <a className={styles.link} href={link.href} target="_blank" rel="noreferrer" aria-label={link.label}>
                {link.text}
              </a>
            )}
          </div>
        )}
      </div>
    </motion.div>
  );
}

/** The inner box's height in px, kept while it resizes; null before the first measure. */
function useMeasuredHeight(ref: RefObject<HTMLElement | null>): number | null {
  const [height, setHeight] = useState<number | null>(null);
  useLayoutEffect(() => {
    const node = ref.current;
    if (node === null) return;
    setHeight(node.offsetHeight);
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => setHeight(node.offsetHeight));
    observer.observe(node);
    return () => observer.disconnect();
  }, [ref]);
  return height;
}

/** The ring, or the icon that stands for the state when there is no room for the ring's words. */
function Lead({
  content,
  size,
  stroke,
  still,
  centered,
}: {
  content: UpdateCardContent;
  size: number;
  stroke: number;
  still: boolean;
  centered: boolean;
}): ReactElement {
  const icon =
    content.tone === 'ready' ? (
      <Check size={centered ? 14 : 10} strokeWidth={2} />
    ) : content.tone === 'out' ? (
      <ArrowDownToLine size={centered ? 14 : 10} strokeWidth={1.8} />
    ) : (
      <span className={styles.ringText}>{content.ringText}</span>
    );
  const centerId = content.tone === 'progress' ? `p:${content.ringText}` : content.tone;
  return (
    <Ring size={size} stroke={stroke} progress={content.progress} tone={content.tone} still={still}>
      {centered || content.tone !== 'progress' ? (
        <Swap id={centered ? centerId : content.tone} still={still} className={styles.ringCenter}>
          {icon}
        </Swap>
      ) : null}
    </Ring>
  );
}

/** A progress ring. The arc springs to its new length without overshoot; its color follows the tone. */
function Ring({
  size,
  stroke,
  progress,
  tone,
  still,
  children,
}: {
  size: number;
  stroke: number;
  progress: number;
  tone: UpdateCardTone;
  still: boolean;
  children?: ReactNode;
}): ReactElement {
  const r = (size - stroke) / 2;
  const c = size / 2;
  return (
    <span className={styles.ring} data-tone={tone} style={{ width: size, height: size }} aria-hidden="true">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className={styles.ringSvg}>
        <circle className={styles.ringTrack} cx={c} cy={c} r={r} strokeWidth={stroke} fill="none" />
        <motion.circle
          className={styles.ringValue}
          cx={c}
          cy={c}
          r={r}
          strokeWidth={stroke}
          fill="none"
          pathLength={1}
          strokeDasharray="1 1"
          strokeLinecap="round"
          initial={false}
          animate={{ strokeDashoffset: 1 - progress, opacity: progress > 0 ? 1 : 0 }}
          transition={
            still
              ? { duration: 0 }
              : { strokeDashoffset: motionX.spring.expand, opacity: { duration: motionTokens.duration.fast, ease } }
          }
        />
      </svg>
      {children}
    </span>
  );
}

/** One crossfade per change in one grid cell, so nothing shifts: the old content leaves fast, the new one rises 2px. */
function Swap({
  id,
  children,
  className,
  still,
}: {
  id: string;
  children: ReactNode;
  className?: string;
  still: boolean;
}): ReactElement {
  return (
    <span className={className === undefined ? styles.swap : `${styles.swap} ${className}`}>
      <AnimatePresence initial={false}>
        <motion.span
          key={id}
          className={styles.swapItem}
          initial={still ? false : { opacity: 0, y: motionX.swap.rise }}
          animate={{
            opacity: 1,
            y: 0,
            transition: still ? { duration: 0 } : { duration: motionX.swap.in.duration, ease },
          }}
          exit={{ opacity: 0, transition: still ? { duration: 0 } : { duration: motionX.swap.out.duration, ease } }}
        >
          {children}
        </motion.span>
      </AnimatePresence>
    </span>
  );
}

/** The pill's label: its width springs to the measured text while the text crossfades. The first paint settles at once. */
function MorphText({ text, still }: { text: string; still: boolean }): ReactElement {
  const measure = useRef<HTMLSpanElement>(null);
  const last = useRef<string | null>(null);
  const [size, setSize] = useState<{ width: number | 'auto'; animate: boolean }>({ width: 'auto', animate: false });
  useLayoutEffect(() => {
    const node = measure.current;
    if (node === null || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      const current = node.textContent;
      const animate = last.current !== null && last.current !== current;
      last.current = current;
      setSize({ width: Math.ceil(node.getBoundingClientRect().width), animate });
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return (
    <motion.span
      className={styles.pillLabel}
      initial={false}
      animate={{ width: size.width }}
      transition={size.animate && !still ? motionX.spring.morph : { duration: 0 }}
    >
      <span ref={measure} className={styles.pillMeasure} aria-hidden="true">
        {text}
      </span>
      <Swap id={text} still={still}>
        <span className={styles.truncate}>{text}</span>
      </Swap>
    </motion.span>
  );
}
