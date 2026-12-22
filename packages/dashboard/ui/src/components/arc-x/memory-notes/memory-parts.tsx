// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { animate, motion, useMotionValue, type Variants } from 'motion/react';
import { Fragment, useLayoutEffect, useRef, type ReactElement, type ReactNode } from 'react';

import { formatDay } from '../../../lib/format';
import { splitWhitespace } from '../../../lib/text-scan';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './memory-notes.module.css';

const easeOut = [...motionTokens.ease.standard] as [number, number, number, number];

/** Rows, groups and notes open and close on a spring; their content fades in a beat behind. `custom` is static motion. */
export const presence: Variants = {
  hidden: { height: 0, opacity: 0 },
  shown: (still: boolean) => ({
    height: 'auto',
    opacity: 1,
    transition: still
      ? { duration: 0 }
      : {
          height: motionX.spring.reshape,
          opacity: { duration: motionTokens.duration.fast, ease: easeOut, delay: motionTokens.stagger.item },
        },
  }),
  gone: (still: boolean) => ({
    height: 0,
    opacity: 0,
    transition: still
      ? { duration: 0 }
      : {
          height: motionX.spring.reshape,
          opacity: { duration: motionTokens.duration.instant, ease: easeOut },
        },
  }),
};

/**
 * Follows its content's height on a spring, so a row that turns into its editor never resizes in one frame. It clips only
 * while it moves, so focus rings inside are whole at rest.
 */
export function AutoHeight({ children }: { children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const outer = useRef<HTMLDivElement>(null);
  const inner = useRef<HTMLDivElement>(null);
  const height = useMotionValue<number | 'auto'>('auto');
  const measured = useRef(false);
  useLayoutEffect(() => {
    const node = inner.current;
    if (node === null || typeof ResizeObserver === 'undefined') return;
    let controls: ReturnType<typeof animate> | undefined;
    const settle = (): void => outer.current?.removeAttribute('data-moving');
    const observer = new ResizeObserver(([entry]) => {
      if (entry === undefined) return;
      const next = Math.round(entry.borderBoxSize?.[0]?.blockSize ?? node.offsetHeight);
      const current = height.get();
      controls?.stop();
      if (!measured.current || still || current === 'auto') {
        measured.current = true;
        height.jump(next);
        settle();
        return;
      }
      if (current === next) return settle();
      outer.current?.setAttribute('data-moving', '');
      controls = animate(height, next, { ...motionX.spring.reshape, onComplete: settle });
    });
    observer.observe(node);
    return () => {
      observer.disconnect();
      controls?.stop();
    };
  }, [height, still]);
  return (
    <motion.div ref={outer} className={styles.autoHeight} style={{ height }}>
      <div ref={inner} className={styles.autoHeightInner}>
        {children}
      </div>
    </motion.div>
  );
}

/** Lower case, one code unit for one code unit, so an index in the result is an index in `text`. */
function fold(text: string): string {
  const lower = text.toLowerCase();
  if (lower.length === text.length) return lower;
  let out = '';
  for (let i = 0; i < text.length; i += 1) {
    const unit = text[i]!.toLowerCase();
    out += unit.length === 1 ? unit : text[i];
  }
  return out;
}

/** The words of a search; a text matches when it holds every one of them, in any order. */
export function searchWords(query: string): string[] {
  return splitWhitespace(fold(query));
}

export function matchesWords(texts: readonly (string | null)[], words: readonly string[]): boolean {
  const folded = texts.filter((text) => text !== null).map(fold);
  return words.every((word) => folded.some((text) => text.includes(word)));
}

/** The text with each found word marked, so it shows why a note is listed. */
export function Matched({ text, words }: { text: string; words: readonly string[] }): ReactElement {
  if (words.length === 0) return <>{text}</>;
  const lower = fold(text);
  const parts: ReactNode[] = [];
  let from = 0;
  while (from < text.length) {
    let at = -1;
    let length = 0;
    for (const word of words) {
      const found = lower.indexOf(word, from);
      if (found === -1 || (at !== -1 && (found > at || (found === at && word.length <= length)))) continue;
      at = found;
      length = word.length;
    }
    if (at === -1) break;
    if (at > from) parts.push(text.slice(from, at));
    parts.push(
      <mark key={at} className={styles.match}>
        {text.slice(at, at + length)}
      </mark>,
    );
    from = at + length;
  }
  if (from < text.length) parts.push(text.slice(from));
  return <>{parts}</>;
}

/** Short facts on one line, with a dot between two; a line that wraps never starts or ends with the dot. */
export function Facts({ facts }: { facts: readonly ReactNode[] }): ReactElement {
  return (
    <span className={styles.factsClip}>
      <span className={styles.facts}>
        {facts.map((fact, index) => (
          <Fragment key={index}>
            {index === 0 ? null : ' '}
            <span className={styles.fact}>{fact}</span>
          </Fragment>
        ))}
      </span>
    </span>
  );
}

/** `Dec 22`, and `Dec 22, 2025` for a day of another year. */
export function noteDay(ms: number, now: number = Date.now()): string {
  const year = new Date(ms).getFullYear();
  return year === new Date(now).getFullYear() ? formatDay(ms) : `${formatDay(ms)}, ${year}`;
}

/** The message of a failed call, or `fallback` when it has none. */
export function failureText(reason: unknown, fallback: string): string {
  return reason instanceof Error && reason.message !== '' ? reason.message : fallback;
}
