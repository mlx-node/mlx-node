// Adapted from the Arc block otp-input (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { AnimatePresence, motion, useAnimate, type Transition } from 'motion/react';
import {
  Fragment,
  useEffect,
  useId,
  useImperativeHandle,
  useRef,
  useState,
  type ChangeEvent,
  type ClipboardEvent,
  type FocusEvent,
  type KeyboardEvent,
  type ReactElement,
  type Ref,
} from 'react';

import { cn } from '../../../lib/cn';
import { isAsciiDigit } from '../../../lib/text-scan';
import { motionTokens } from '../../arc/motion-tokens';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './code-field.module.css';

export type CodeFieldCharset = 'digits' | 'hex';

export interface CodeFieldHandle {
  /** Focuses the cell at `index` (default 0). */
  focus(index?: number): void;
}

export interface CodeFieldProps {
  /** Visible label and group name; each cell is named with it and its position. */
  label: string;
  length: number;
  /** Cells per group, drawn with a gap between groups, e.g. [3, 3]. Default one group. */
  groups?: readonly number[];
  /** Drawn between groups, e.g. '-'. Decorative: not part of the value. */
  separator?: string;
  /** digits: 0-9. hex: 0-9 and A-F, typed or pasted lower case becomes upper case. Default digits. */
  charset?: CodeFieldCharset;
  /** Controlled value, no separator: the typed characters in order, `length` long only once every cell holds one. */
  value: string;
  onChange?: (value: string) => void;
  description?: string;
  /** Sets aria-invalid and shakes the row once when it changes. */
  error?: string;
  autoFocus?: boolean;
  disabled?: boolean;
  /** Shows the value in the same cells with no inputs; a screen reader reads the label and the characters. */
  readOnly?: boolean;
  /** sm: 36 px cells at --text-base. md: 42 px at --text-lg. lg: 44 px at --text-xl. Default md. */
  size?: 'sm' | 'md' | 'lg';
  className?: string;
  ref?: Ref<CodeFieldHandle>;
}

/** Keeps the characters the charset allows, so a pasted `a1b2 c3d4` or `482-913` fills the cells. */
function cleanCode(raw: string, charset: CodeFieldCharset): string {
  let out = '';
  for (const ch of raw) {
    if (charset === 'digits') {
      if (isAsciiDigit(ch)) out += ch;
      continue;
    }
    const upper = ch.toUpperCase();
    if (upper.length === 1 && (isAsciiDigit(upper) || (upper >= 'A' && upper <= 'F'))) out += upper;
  }
  return out;
}

function cellsOf(value: string, length: number): string[] {
  return Array.from({ length }, (_, index) => value[index] ?? '');
}

/** Splits `length` cells into the given groups; a short or missing list puts the rest in a last group. */
function groupSizes(length: number, groups: readonly number[] | undefined): number[] {
  const sizes: number[] = [];
  let left = length;
  for (const size of groups ?? []) {
    if (left <= 0) break;
    const take = Math.min(Math.max(0, Math.floor(size)), left);
    if (take > 0) sizes.push(take);
    left -= take;
  }
  if (left > 0) sizes.push(left);
  return sizes;
}

/** Changed words rise in and unblur while unchanged words hold still. Assistive tech reads the plain copy. */
function MotionText({ text }: { text: string }): ReactElement {
  const still = useStaticMotion();
  const words = text.split(' ');
  return (
    <>
      <span className={styles.srOnly}>{text}</span>
      <span className={styles.words} aria-hidden="true">
        <AnimatePresence initial={false} mode="popLayout">
          {words.map((word, index) => (
            <motion.span
              key={`${index}:${word}`}
              className={styles.word}
              initial={
                still ? { opacity: 0 } : { opacity: 0, y: '0.35em', filter: `blur(${motionTokens.blur.soft}px)` }
              }
              animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
              exit={
                still
                  ? { opacity: 0, transition: { duration: 0 } }
                  : {
                      opacity: 0,
                      y: '-0.35em',
                      filter: `blur(${motionTokens.blur.subtle}px)`,
                      transition: { duration: motionTokens.duration.instant, ease: [...motionTokens.ease.standard] },
                    }
              }
              transition={
                still
                  ? { duration: motionTokens.duration.instant }
                  : { duration: motionTokens.duration.standard, ease: [...motionTokens.ease.enter] }
              }
            >
              {index < words.length - 1 ? `${word} ` : word}
            </motion.span>
          ))}
        </AnimatePresence>
      </span>
    </>
  );
}

/** The row follows the measured copy, so a longer message that wraps opens its next line instead of snapping. */
function MessageRow({
  id,
  text,
  className,
  alert,
}: {
  id?: string;
  text: string;
  className: string;
  alert?: boolean;
}): ReactElement {
  const still = useStaticMotion();
  const copyRef = useRef<HTMLSpanElement>(null);
  const [height, setHeight] = useState<number | 'auto'>('auto');
  useEffect(() => {
    const node = copyRef.current;
    if (node === null || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) =>
      setHeight(entry?.borderBoxSize?.[0]?.blockSize ?? node.offsetHeight),
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return (
    <motion.span
      className={styles.messageSlot}
      initial={{ height: 0, opacity: 0 }}
      animate={{ height, opacity: 1 }}
      exit={{
        height: 0,
        opacity: 0,
        transition: still
          ? { duration: 0 }
          : { height: motionTokens.spring.smooth, opacity: { duration: motionTokens.duration.instant } },
      }}
      transition={
        still
          ? { duration: 0 }
          : { height: motionTokens.spring.smooth, opacity: { duration: motionTokens.duration.fast } }
      }
    >
      <motion.span
        ref={copyRef}
        id={id}
        className={className}
        role={alert === true ? 'alert' : undefined}
        initial={still ? false : { y: '0.35em', filter: `blur(${motionTokens.blur.subtle}px)` }}
        animate={{ y: 0, filter: 'blur(0px)' }}
        transition={{ duration: still ? 0 : motionTokens.duration.standard, ease: [...motionTokens.ease.enter] }}
      >
        <MotionText text={text} />
      </motion.span>
    </motion.span>
  );
}

/** Helper and error copy: the row opens its height on a spring, then the words settle in. */
function FieldMessage({
  id,
  text,
  className,
  alert,
}: {
  id?: string;
  text?: string;
  className: string;
  alert?: boolean;
}): ReactElement {
  return (
    <AnimatePresence initial={false}>
      {text !== undefined && text.length > 0 ? (
        <MessageRow key="message" id={id} text={text} className={className} alert={alert} />
      ) : null}
    </AnimatePresence>
  );
}

/** The cells in their groups, with the separator between groups. */
function Cells({
  sizes,
  separator,
  cell,
}: {
  sizes: readonly number[];
  separator: string | undefined;
  cell: (index: number) => ReactElement;
}): ReactElement {
  let start = 0;
  return (
    <>
      {sizes.map((size, group) => {
        const first = start;
        start += size;
        return (
          <Fragment key={group}>
            {group > 0 ? (
              <span
                className={styles.separator}
                data-empty={separator === undefined ? '' : undefined}
                aria-hidden="true"
              >
                {separator}
              </span>
            ) : null}
            <span className={styles.group}>{Array.from({ length: size }, (_, offset) => cell(first + offset))}</span>
          </Fragment>
        );
      })}
    </>
  );
}

/**
 * A row of one-character cells for a PIN or a code: paste fill, one gliding focus border, characters that rise in,
 * one shake on a new error. Groups split the row, a separator can sit between them, and `readOnly` shows a value in
 * the same cells for someone to read and type elsewhere.
 */
export function CodeField({
  label,
  length,
  groups,
  separator,
  charset = 'digits',
  value,
  onChange,
  description,
  error,
  autoFocus = false,
  disabled = false,
  readOnly = false,
  size = 'md',
  className,
  ref,
}: CodeFieldProps): ReactElement {
  const generatedId = useId();
  const still = useStaticMotion();
  const [scope, animate] = useAnimate<HTMLDivElement>();
  const inputRefs = useRef<(HTMLInputElement | null)[]>([]);
  // An emptied cell keeps its place while `value` is still what these cells make; any other value fills from the start.
  const [typed, setTyped] = useState<readonly string[]>(() => cellsOf(value, length));
  const values = typed.length === length && typed.join('') === value.slice(0, length) ? typed : cellsOf(value, length);
  if (values !== typed) setTyped(values);
  const sizes = groupSizes(length, groups);
  const hintId = description !== undefined && description.length > 0 ? `${generatedId}-description` : undefined;
  const hasError = error !== undefined && error.length > 0;
  const errorId = hasError ? `${generatedId}-error` : undefined;
  const describedBy = [hintId, errorId].filter((part) => part !== undefined).join(' ') || undefined;
  const unit = charset === 'digits' ? 'digit' : 'character';
  const focusAt = (index: number): void => inputRefs.current[Math.max(0, Math.min(index, length - 1))]?.focus();

  useImperativeHandle(ref, () => ({ focus: (index = 0) => focusAt(index) }));

  // One ring for the whole row. It glides between cells while focus stays inside, and fades in where focus lands
  // when it arrives from outside.
  const [ring, setRing] = useState({ x: 0, width: 0, shown: false, glide: false });
  // A paste fills several cells in one update; those characters land as a short left to right wave.
  const [fill, setFill] = useState({ cells: values, wave: false });
  if (fill.cells !== values) {
    let changed = 0;
    for (let index = 0; index < length; index += 1)
      if ((fill.cells[index] ?? '') !== (values[index] ?? '')) changed += 1;
    setFill({ cells: values, wave: changed > 1 });
  }
  const lastError = useRef(error);

  useEffect(() => {
    if (autoFocus && !readOnly) inputRefs.current[0]?.focus();
  }, [autoFocus, readOnly]);

  // Cells shrink at narrow widths; keep the ring on the focused cell when the row resizes.
  useEffect(() => {
    const row = scope.current;
    if (readOnly || row === null || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      const active = document.activeElement;
      const slot = row.contains(active) ? active?.parentElement : null;
      if (!(slot instanceof HTMLElement)) return;
      setRing((current) =>
        current.x === slot.offsetLeft && current.width === slot.offsetWidth
          ? current
          : { ...current, x: slot.offsetLeft, width: slot.offsetWidth, glide: false },
      );
    });
    observer.observe(row);
    return () => observer.disconnect();
  }, [scope, readOnly]);

  // A new error nudges the row side to side once, so a rejected code reads as a response to the attempt.
  useEffect(() => {
    if (hasError && error !== lastError.current && !still && scope.current !== null) {
      void animate(
        scope.current,
        { x: [0, -6, 5, -3, 2, 0] },
        {
          duration: motionTokens.duration.standard + motionTokens.duration.instant,
          ease: [...motionTokens.ease.standard],
        },
      );
    }
    lastError.current = error;
  }, [error, hasError, still, animate, scope]);

  const commit = (next: string[]): void => {
    setTyped(next);
    onChange?.(next.join(''));
  };

  const fillFrom = (index: number, characters: string): void => {
    const next = values.slice();
    const taken = characters.slice(0, length - index);
    for (let offset = 0; offset < taken.length; offset += 1) next[index + offset] = taken[offset];
    commit(next);
    focusAt(Math.min(index + taken.length, length - 1));
  };

  const handleChange = (index: number, event: ChangeEvent<HTMLInputElement>): void => {
    const raw = cleanCode(event.target.value, charset);
    if (raw.length <= 1) {
      const next = values.slice();
      next[index] = raw;
      commit(next);
      if (raw.length === 1 && index < length - 1) focusAt(index + 1);
      return;
    }
    fillFrom(index, raw);
  };

  const handlePaste = (index: number, event: ClipboardEvent<HTMLInputElement>): void => {
    event.preventDefault();
    const pasted = cleanCode(event.clipboardData.getData('text'), charset);
    if (pasted.length > 0) fillFrom(index, pasted);
  };

  const handleKeyDown = (index: number, event: KeyboardEvent<HTMLInputElement>): void => {
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      focusAt(index - 1);
    }
    if (event.key === 'ArrowRight') {
      event.preventDefault();
      focusAt(index + 1);
    }
    if (event.key === 'Backspace' && values[index] === '' && index > 0) {
      event.preventDefault();
      const next = values.slice();
      next[index - 1] = '';
      commit(next);
      focusAt(index - 1);
    }
    if (event.key === 'Delete' && values[index] !== '') {
      const next = values.slice();
      next[index] = '';
      commit(next);
    }
  };

  const handleFocus = (event: FocusEvent<HTMLInputElement>): void => {
    const input = event.currentTarget;
    // A filled cell is selected, so a typed character replaces it instead of being stopped by maxLength.
    input.select();
    const slot = input.parentElement;
    if (slot === null) return;
    setRing((current) => ({ x: slot.offsetLeft, width: slot.offsetWidth, shown: true, glide: current.shown }));
  };

  const handleBlur = (event: FocusEvent<HTMLInputElement>): void => {
    const next = event.relatedTarget;
    if (!(next instanceof Node) || scope.current === null || !scope.current.contains(next)) {
      setRing((current) => ({ ...current, shown: false, glide: false }));
    }
  };

  const glyphTransition = (index: number): Transition =>
    still
      ? { duration: motionTokens.duration.instant }
      : {
          duration: motionTokens.duration.standard,
          ease: [...motionTokens.ease.enter],
          delay: readOnly || fill.wave ? index * motionTokens.stagger.item : 0,
        };

  const glyph = (index: number, character: string): ReactElement | null =>
    character === '' ? null : (
      <motion.span
        key={character}
        className={styles.glyph}
        aria-hidden="true"
        initial={
          still
            ? { opacity: 0 }
            : {
                opacity: 0,
                y: '0.35em',
                filter: `blur(${readOnly ? motionTokens.blur.subtle : motionTokens.blur.soft}px)`,
              }
        }
        animate={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
        exit={
          still
            ? { opacity: 0, transition: { duration: 0 } }
            : {
                opacity: 0,
                scale: 0.9,
                filter: `blur(${motionTokens.blur.subtle}px)`,
                transition: { duration: motionTokens.duration.instant, ease: [...motionTokens.ease.standard] },
              }
        }
        transition={glyphTransition(index)}
      >
        {character}
      </motion.span>
    );

  if (readOnly) {
    return (
      <div className={cn(styles.field, className)} data-size={size}>
        <span className={styles.label} aria-hidden="true">
          {label}
        </span>
        <span className={styles.srOnly}>{`${label} ${values.join(' ')}`}</span>
        <div className={styles.inputs} data-readonly="" aria-hidden="true">
          <Cells
            sizes={sizes}
            separator={separator}
            cell={(index) => (
              <span key={index} className={styles.slot}>
                <span className={styles.box} />
                <AnimatePresence>{glyph(index, values[index] ?? '')}</AnimatePresence>
              </span>
            )}
          />
        </div>
        <FieldMessage id={hintId} text={description} className={styles.description} />
      </div>
    );
  }

  return (
    <div className={cn(styles.field, className)} data-size={size}>
      <span className={styles.label}>{label}</span>
      <div
        ref={scope}
        className={styles.inputs}
        role="group"
        aria-label={label}
        data-invalid={hasError ? '' : undefined}
      >
        <Cells
          sizes={sizes}
          separator={separator}
          cell={(index) => {
            const character = values[index] ?? '';
            return (
              <span key={index} className={styles.slot}>
                <input
                  ref={(node) => {
                    inputRefs.current[index] = node;
                  }}
                  className={styles.input}
                  aria-label={`${label}, ${unit} ${index + 1} of ${length}`}
                  aria-describedby={describedBy}
                  aria-invalid={hasError ? true : undefined}
                  value={character}
                  data-filled={character !== '' ? '' : undefined}
                  maxLength={1}
                  inputMode={charset === 'digits' ? 'numeric' : 'text'}
                  autoComplete={index === 0 ? 'one-time-code' : 'off'}
                  autoCapitalize={charset === 'hex' ? 'characters' : 'off'}
                  autoCorrect="off"
                  spellCheck={false}
                  disabled={disabled}
                  onChange={(event) => handleChange(index, event)}
                  onPaste={(event) => handlePaste(index, event)}
                  onKeyDown={(event) => handleKeyDown(index, event)}
                  onFocus={handleFocus}
                  onBlur={handleBlur}
                />
                {/* The input text is transparent; this copy of the character rises into the cell and unblurs. */}
                <AnimatePresence initial={false}>{glyph(index, character)}</AnimatePresence>
              </span>
            );
          }}
        />
        <motion.span
          className={styles.ring}
          aria-hidden="true"
          initial={false}
          animate={{ x: ring.x, width: ring.width, opacity: ring.shown ? 1 : 0, scale: ring.shown ? 1 : 0.94 }}
          transition={
            still
              ? { duration: 0 }
              : {
                  x: ring.glide ? motionTokens.spring.snappy : { duration: 0 },
                  width: { duration: 0 },
                  scale: motionTokens.spring.snappy,
                  opacity: { duration: motionTokens.duration.fast },
                }
          }
        />
      </div>
      <FieldMessage id={hintId} text={description} className={styles.description} />
      <FieldMessage id={errorId} text={error} className={styles.error} alert />
    </div>
  );
}
