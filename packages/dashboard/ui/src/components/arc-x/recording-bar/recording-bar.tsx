// Adapted from the Arc Pro component dictation-button (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Check, X } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState, type ReactElement, type Ref } from 'react';

import { formatElapsed } from '../../../lib/chat-turns';
import { IconButton } from '../icon-button/icon-button';
import { useStaticMotion } from '../motion/use-static-motion';
import { SwapText } from '../swap-text/swap-text';
import styles from './recording-bar.module.css';

/** px; the stylesheet has the same bar width, gap and height at rest. */
const BAR = { width: 3, gap: 2, min: 3, max: 22 } as const;
/** ms between two samples: a new one comes in on the right. */
export const RECORDING_TICK = 60;
/** ms in which a bar goes most of the way to its sample. */
const GLIDE = 55;
/** The share of the way to a louder and to a quieter level that one sample goes. */
const ATTACK = 0.7;
const RELEASE = 0.45;

/** A fixed outline for reduced motion: the bars answer the voice in place and nothing travels. */
function envelope(index: number): number {
  return 0.35 + 0.65 * Math.abs(Math.sin(index * 1.7 + 0.6));
}

/** A gentle power curve, so loud syllables do not pin every bar at the top. */
function barHeight(level: number): number {
  return BAR.min + Math.min(1, Math.max(0, level)) ** 1.35 * (BAR.max - BAR.min);
}

function Waveform({ level, sampleAt }: Pick<RecordingBarProps, 'level' | 'sampleAt'>): ReactElement {
  const still = useStaticMotion();
  const root = useRef<HTMLSpanElement>(null);
  const [count, setCount] = useState(0);
  const samples = useRef<number[]>([]);
  const shown = useRef<number[]>([]);
  const smooth = useRef(0);
  const read = useRef(level);
  useLayoutEffect(() => {
    read.current = level;
  });

  // As many bars as fit whole.
  useLayoutEffect(() => {
    const node = root.current;
    if (node === null) return;
    const fit = (): void => {
      const width = node.clientWidth;
      if (width > 0) setCount(Math.max(4, Math.floor((width + BAR.gap) / (BAR.width + BAR.gap))));
    };
    fit();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(fit);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const live = level !== null;
  const fixed = sampleAt !== undefined;
  useEffect(() => {
    const node = root.current;
    if (node === null || fixed) return;
    const bars = Array.from(node.children) as HTMLElement[];
    const n = bars.length;
    for (const buffer of [samples.current, shown.current]) {
      while (buffer.length < n) buffer.unshift(0);
      buffer.splice(0, buffer.length - n);
    }
    const s = samples.current;
    const d = shown.current;
    const paint = (i: number): void => {
      bars[i].style.height = `${barHeight(d[i]).toFixed(2)}px`;
    };
    for (let i = 0; i < n; i += 1) paint(i);

    let frame = 0;
    let last = 0;
    let owed = 0;
    let onScreen = true;
    const draw = (now: number): void => {
      frame = 0;
      const passed = last === 0 ? 16 : Math.min(64, now - last);
      last = now;
      owed += passed;
      while (owed >= RECORDING_TICK) {
        owed -= RECORDING_TICK;
        const target = read.current?.() ?? 0;
        smooth.current += (target - smooth.current) * (target > smooth.current ? ATTACK : RELEASE);
        if (!live) for (let i = 0; i < n; i += 1) s[i] *= 0.6;
        else if (still) for (let i = 0; i < n; i += 1) s[i] = smooth.current * envelope(i);
        else {
          s.shift();
          s.push(smooth.current);
        }
      }
      const step = 1 - Math.exp(-passed / GLIDE);
      let moving = false;
      for (let i = 0; i < n; i += 1) {
        const next = d[i] + (s[i] - d[i]) * step;
        if (Math.abs(next - d[i]) > 0.0005) {
          d[i] = next;
          paint(i);
        }
        if (s[i] > 0.002 || d[i] > 0.002) moving = true;
      }
      if (live || moving) wake();
    };
    const wake = (): void => {
      if (frame !== 0 || !onScreen || document.hidden) return;
      frame = requestAnimationFrame(draw);
    };
    const resume = (): void => {
      last = 0;
      wake();
    };
    const observer =
      typeof IntersectionObserver === 'undefined'
        ? undefined
        : new IntersectionObserver(([entry]) => {
            onScreen = entry?.isIntersecting ?? true;
            resume();
          });
    observer?.observe(node);
    document.addEventListener('visibilitychange', resume);
    wake();
    return () => {
      cancelAnimationFrame(frame);
      observer?.disconnect();
      document.removeEventListener('visibilitychange', resume);
    };
  }, [live, fixed, still, count]);

  return (
    <span ref={root} className={styles.wave} data-live={live || fixed ? '' : undefined} aria-hidden="true">
      {Array.from({ length: count }, (_, index) => (
        <span
          key={index}
          style={sampleAt === undefined ? undefined : { height: barHeight(sampleAt(count - 1 - index)) }}
        />
      ))}
    </span>
  );
}

export interface RecordingBarProps {
  /** Reads the loudness now, 0 to 1. Null while the microphone starts: a row of quiet dots and no Finish. */
  level: (() => number) | null;
  /** A drawn wave in place of the live one: the level `ago` samples of {@link RECORDING_TICK} before now. */
  sampleAt?: (ago: number) => number;
  /** ms recorded so far. */
  elapsed: number;
  /** The recording soon ends by itself. */
  ending?: boolean;
  cancelLabel: string;
  finishLabel: string;
  finishRef?: Ref<HTMLButtonElement>;
  onCancel: () => void;
  onFinish: () => void;
}

/** One recording: cancel, the live wave, the time and Finish. The wave is painted without React renders. */
export function RecordingBar(props: RecordingBarProps): ReactElement {
  const ready = props.level !== null || props.sampleAt !== undefined;
  return (
    <div className={styles.root}>
      <IconButton
        className={styles.round}
        size="md"
        label={props.cancelLabel}
        icon={<X size={16} strokeWidth={1.75} aria-hidden="true" />}
        onClick={props.onCancel}
      />
      <Waveform level={props.level} sampleAt={props.sampleAt} />
      <span className={styles.time} data-ending={props.ending === true ? '' : undefined} aria-hidden="true">
        <SwapText text={formatElapsed(props.elapsed)} granularity="char" />
      </span>
      {/* No tooltip: Finish takes the focus by itself, and a tooltip would open over the panel. */}
      <IconButton
        ref={props.finishRef}
        className={styles.round}
        size="md"
        variant="primary"
        tooltip={false}
        label={props.finishLabel}
        icon={<Check size={16} strokeWidth={2} aria-hidden="true" />}
        aria-disabled={ready ? undefined : true}
        data-off={ready ? undefined : ''}
        onClick={() => {
          if (ready) props.onFinish();
        }}
      />
    </div>
  );
}
