import { motion } from 'motion/react';
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactElement } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './stop-strip.module.css';
import type { RouteStop } from './types';

export interface StopStripProps {
  stops: readonly RouteStop[];
  picked: string;
  /** The start of the ids of the chips and the id of the card they show. */
  chipId: string;
  cardId: string;
  onPick: (id: string) => void;
}

const { duration, spring } = motionTokens;

/** The stops of a way in the order of the trip, each with the number of its place. */
export function StopStrip({ stops, picked, chipId, cardId, onPick }: StopStripProps): ReactElement {
  const still = useStaticMotion();
  const strip = useRef<HTMLDivElement>(null);
  const [edges, setEdges] = useState({ start: false, end: false });

  useLayoutEffect(() => {
    const node = strip.current;
    if (node === null) return;
    const read = (): void => {
      const start = node.scrollLeft > 1;
      const end = node.scrollLeft < node.scrollWidth - node.clientWidth - 1;
      setEdges((now) => (now.start === start && now.end === end ? now : { start, end }));
    };
    read();
    node.addEventListener('scroll', read, { passive: true });
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(read);
    observer?.observe(node);
    for (const chip of node.children) observer?.observe(chip);
    return () => {
      node.removeEventListener('scroll', read);
      observer?.disconnect();
    };
  }, [stops.length]);

  const chipOf = (id: string): HTMLElement | null => document.getElementById(`${chipId}${id}`);
  const before = useRef<string | null>(null);
  useEffect(() => {
    const node = strip.current;
    const chip = document.getElementById(`${chipId}${picked}`);
    if (node === null || chip === null || before.current === picked) return;
    const first = before.current === null;
    before.current = picked;
    node.scrollTo({
      left: chip.offsetLeft - (node.clientWidth - chip.offsetWidth) / 2,
      behavior: first || still ? 'instant' : 'smooth',
    });
  }, [picked, chipId, still]);

  const at = stops.findIndex((stop) => stop.id === picked);
  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
    const to =
      event.key === 'ArrowRight' || event.key === 'ArrowDown'
        ? at + 1
        : event.key === 'ArrowLeft' || event.key === 'ArrowUp'
          ? at - 1
          : event.key === 'Home'
            ? 0
            : event.key === 'End'
              ? stops.length - 1
              : null;
    if (to === null) return;
    event.preventDefault();
    const next = stops[Math.min(stops.length - 1, Math.max(0, to))];
    if (next.id === picked) return;
    onPick(next.id);
    chipOf(next.id)?.focus({ preventScroll: true });
  };

  return (
    <motion.div
      ref={strip}
      layoutScroll
      className={styles.strip}
      role="tablist"
      aria-label={CHAT.genui.stops}
      data-start={edges.start ? '' : undefined}
      data-end={edges.end ? '' : undefined}
      onKeyDown={onKeyDown}
    >
      {stops.map((stop) => (
        <motion.button
          key={stop.id}
          id={`${chipId}${stop.id}`}
          type="button"
          role="tab"
          className={styles.chip}
          aria-selected={stop.id === picked}
          aria-controls={cardId}
          aria-label={fill(CHAT.genui.stopNumber, { number: stop.place + 1, name: stop.name })}
          tabIndex={stop.id === picked ? 0 : -1}
          initial={stop.delay === undefined ? false : { opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: still ? duration.instant : duration.standard, delay: stop.delay }}
          onClick={() => onPick(stop.id)}
        >
          {stop.id === picked ? (
            <motion.span
              layoutId={`${chipId}fill`}
              layoutDependency={picked}
              className={styles.fill}
              transition={still ? { duration: 0 } : spring.morph}
            />
          ) : null}
          <span className={styles.number}>{stop.place + 1}</span>
          <span className={styles.name}>{stop.name}</span>
        </motion.button>
      ))}
    </motion.div>
  );
}
