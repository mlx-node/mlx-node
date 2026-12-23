// Adapted from the Arc item rating (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { Star } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useId, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactElement } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import { halfStars, scoreAt } from './score';
import styles from './star-rating.module.css';

const FADE = { duration: motionTokens.duration.instant };

const indexes = (max: number): number[] => Array.from({ length: max }, (_, index) => index);
const outOf = (score: number | string, max: number): string => fill(CHAT.genui.score, { score, max });

/** How much of star `index` a score fills. */
const share = (score: number, index: number): number => Math.min(1, Math.max(0, score - index));
const cut = (part: number): string => `inset(0 ${(1 - part) * 100}% 0 0)`;

interface StarProps {
  part: number;
  /** What the given score fills, under a preview that shows less. */
  kept?: number;
  pressed?: boolean;
}

function OneStar({ part, kept, pressed = false }: StarProps): ReactElement {
  const still = useStaticMotion();
  const glyph = <Star strokeWidth={1.5} />;
  return (
    <motion.span
      className={styles.star}
      aria-hidden="true"
      initial={false}
      animate={{ scale: pressed && !still ? 0.97 : 1 }}
      transition={motionTokens.spring.snappy}
    >
      <span className={styles.empty}>{glyph}</span>
      {kept === undefined ? null : (
        <motion.span
          className={styles.kept}
          initial={false}
          animate={{ clipPath: cut(kept) }}
          transition={still ? { duration: 0 } : FADE}
        >
          {glyph}
        </motion.span>
      )}
      <motion.span
        className={styles.fill}
        initial={false}
        animate={{ clipPath: cut(part) }}
        transition={still ? { duration: 0 } : FADE}
      >
        {glyph}
      </motion.span>
    </motion.span>
  );
}

function Words({ text, none, sizers }: { text: string; none: boolean; sizers: readonly string[] }): ReactElement {
  return (
    <span className={styles.words} aria-hidden="true" data-none={none ? '' : undefined}>
      {sizers.map((sizer) => (
        <span key={sizer} className={styles.sizer}>
          {sizer}
        </span>
      ))}
      <AnimatePresence initial={false}>
        <motion.span
          key={text}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={FADE}
        >
          {text}
        </motion.span>
      </AnimatePresence>
    </span>
  );
}

export interface StarScoreProps {
  label?: string;
  /** null: it failed. The stars show its nearest half. */
  value: number | null;
  /** The value as it reads: "4.3". */
  text: string;
  max: number;
}

/** A score as a picture. */
export function StarScore({ label, value, text, max }: StarScoreProps): ReactElement {
  const rated = value !== null && value > 0;
  const none = value === null ? '—' : CHAT.genui.notRated;
  const said = rated ? fill(CHAT.genui.scoreSaid, { score: text, max }) : none;
  const stars = rated ? halfStars(value, max) : 0;
  return (
    <div
      className={styles.root}
      role="img"
      aria-label={label === undefined ? said : `${label}: ${said}`}
      data-small=""
      data-rated={rated ? '' : undefined}
    >
      {label === undefined ? null : <span className={styles.label}>{label}</span>}
      <div className={styles.line}>
        <span className={styles.stars}>
          {indexes(max).map((index) => (
            <span key={index} className={styles.cell}>
              <OneStar part={share(stars, index)} />
            </span>
          ))}
        </span>
        <Words text={rated ? outOf(text, max) : none} none={!rated} sizers={[]} />
      </div>
    </div>
  );
}

export interface StarRatingProps {
  label: string;
  /** 0 to `max`, whole; 0 is no rating. */
  value: number;
  max: number;
  disabled?: boolean;
  /** Only the score that is given, not the stars on the way. */
  onValueChange: (score: number) => void;
}

interface Gesture {
  last: number;
  /** The pointer went over another star since it came down. */
  moved: boolean;
  touch: boolean;
}

/** Stars to give a score: a click, a drag over them, or the keys. A second click on the score clears it. */
export function StarRating({ label, value, max, disabled = false, onValueChange }: StarRatingProps): ReactElement {
  const labelId = useId();
  const [preview, setPreview] = useState<number | null>(null);
  const [pressed, setPressed] = useState(0);
  const [cleared, setCleared] = useState(false);
  const radios = useRef<(HTMLButtonElement | null)[]>([]);
  const gesture = useRef<Gesture | null>(null);
  /** The score just given: the preview waits until the pointer is over another star. */
  const given = useRef<number | null>(null);
  const shown = disabled ? value : (preview ?? value);

  const give = (score: number): void => {
    setPreview(null);
    setCleared(score === 0 && value > 0);
    if (score !== value) onValueChange(score);
  };

  const at = (x: number): number => {
    const first = radios.current[0]?.getBoundingClientRect();
    const last = radios.current[max - 1]?.getBoundingClientRect();
    if (first === undefined || last === undefined) return value;
    return scoreAt(x - first.left, last.right - first.left, max);
  };

  const onPointerDown = (event: PointerEvent<HTMLSpanElement>): void => {
    if (disabled || event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const score = at(event.clientX);
    gesture.current = { last: score, moved: false, touch: event.pointerType !== 'mouse' };
    setPressed(score);
    setPreview(score);
  };
  const onPointerMove = (event: PointerEvent<HTMLSpanElement>): void => {
    if (disabled) return;
    const score = at(event.clientX);
    const active = gesture.current;
    if (active !== null) {
      if (score === active.last) return;
      active.last = score;
      active.moved = true;
      setPressed(score);
      setPreview(score);
      return;
    }
    if (event.pointerType !== 'mouse' || given.current === score) return;
    given.current = null;
    setPreview(score);
  };
  const onPointerUp = (event: PointerEvent<HTMLSpanElement>): void => {
    const active = gesture.current;
    gesture.current = null;
    setPressed(0);
    if (active === null) return;
    const score = at(event.clientX);
    given.current = active.touch ? null : score;
    give(!active.moved && score === value ? 0 : score);
    radios.current[Math.max(0, score - 1)]?.focus({ preventScroll: true });
  };
  const stop = (): void => {
    gesture.current = null;
    given.current = null;
    setPressed(0);
    setPreview(null);
  };

  const onKeyDown = (event: KeyboardEvent, own: number): void => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const moves: Readonly<Record<string, number>> = {
      ArrowRight: value + 1,
      ArrowUp: value + 1,
      ArrowLeft: value - 1,
      ArrowDown: value - 1,
      Home: 1,
      End: max,
      Backspace: 0,
      Delete: 0,
      ' ': own,
      Enter: own,
    };
    const digit = event.key.length === 1 && event.key >= '1' && event.key <= '9' ? Number(event.key) : null;
    const to = moves[event.key] ?? (digit !== null && digit <= max ? digit : undefined);
    if (to === undefined) return;
    event.preventDefault();
    const score = Math.min(max, Math.max(0, to));
    give(score);
    radios.current[Math.max(0, score - 1)]?.focus();
  };

  const words = (score: number): string => (score === 0 ? CHAT.genui.notRated : outOf(score, max));
  return (
    <div className={styles.root} data-rated={shown > 0 ? '' : undefined} data-disabled={disabled ? '' : undefined}>
      <span id={labelId} className={styles.label}>
        {label}
      </span>
      <div className={styles.line}>
        <span
          className={styles.stars}
          role="radiogroup"
          aria-labelledby={labelId}
          aria-disabled={disabled || undefined}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={stop}
          onPointerLeave={() => {
            if (gesture.current === null) stop();
          }}
        >
          {indexes(max).map((index) => {
            const own = index + 1;
            return (
              <span key={own} className={styles.cell}>
                <OneStar part={share(shown, index)} kept={share(value, index)} pressed={pressed === own} />
                <button
                  ref={(node) => {
                    radios.current[index] = node;
                  }}
                  type="button"
                  role="radio"
                  className={styles.hit}
                  aria-checked={value === own}
                  aria-label={fill(CHAT.genui.stars, { score: own, max })}
                  tabIndex={own === Math.max(1, value) ? 0 : -1}
                  disabled={disabled}
                  onKeyDown={(event) => onKeyDown(event, own)}
                  onClick={(event) => {
                    // The pointer already gave its score; this is a press from a screen reader.
                    if (event.detail === 0) give(own);
                  }}
                />
              </span>
            );
          })}
        </span>
        <Words text={words(shown)} none={shown === 0} sizers={[words(0), words(max)]} />
      </div>
      <span className={styles.srOnly} aria-live="polite">
        {cleared ? CHAT.genui.ratingCleared : ''}
      </span>
    </div>
  );
}
