import { Check } from 'lucide-react';
import { animate, motion, useMotionValue, useMotionValueEvent, useTransform, type MotionValue } from 'motion/react';
import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type ReactElement } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { NO_VALUE } from '../../../lib/format';
import { motionTokens } from '../../arc/motion-tokens';
import { svgId } from '../chart/paths';
import { percentText } from '../chart/percent';
import { useChartSize } from '../chart/use-chart-size';
import { useStaticMotion } from '../motion/use-static-motion';
import { NumberValue } from '../number-value/number-value';
import styles from './ring-dial.module.css';
import { DIAL, DIAL_CENTER, ringArc, ringBands, ringShare, type RingBand } from './rings';

export interface RingGoal {
  key: string;
  label: string;
  /** Null draws an empty ring and "—". */
  value: number | null;
  max: number;
  /** "8,200" and "10,000 steps". */
  valueText: string;
  maxText: string;
}

export interface RingDialProps {
  label: string;
  /** Over the dial; none draws no line. */
  title?: string;
  /** The dial stands on the page, not on a card: the edge of a marker takes the color of the page. */
  onPage?: boolean;
  /** 1 to 4, from the outside in. */
  rings: readonly RingGoal[];
  /** The arcs sweep from 0. */
  enter?: boolean;
}

/** From this width the list stands beside the dial. */
const WIDE = 480;
const colorOf = (index: number): string => `var(--model-${String(index + 1)})`;

/** "82%" read aloud: the signs of the short forms are words. */
function percentWords(text: string): string {
  const number = text.slice(text.startsWith('<') || text.startsWith('>') ? 1 : 0, -1);
  const word = text.startsWith('<')
    ? CHAT.genui.percentUnder
    : text.startsWith('>')
      ? CHAT.genui.percentOver
      : CHAT.genui.percent;
  return fill(word, { count: number });
}

interface RingProps {
  band: RingBand;
  color: string;
  index: number;
  shares: MotionValue<readonly number[]>;
  back: boolean;
  id: string;
}

/** Ticks all around, a mask that opens over the filled ones, a thin second lap inside the band, a marker at the end. */
function Ring({ band, color, index, shares, back, id }: RingProps): ReactElement {
  const share = useTransform(shares, (all) => ringArc(all[index] ?? 0));
  const arc = useTransform(share, (now) => now.arc);
  const lap = useTransform(share, (now) => now.lap);
  const lapOpacity = useTransform(share, (now) => (now.lap > 0 ? 1 : 0));
  // Written to the attribute: motion gives the transform of an SVG element another center.
  const marker = useRef<SVGGElement | null>(null);
  const place = (now: { turn: number }): void => {
    marker.current?.setAttribute(
      'transform',
      `rotate(${now.turn.toFixed(2)} ${String(DIAL_CENTER)} ${String(DIAL_CENTER)})`,
    );
  };
  useLayoutEffect(() => place(share.get()));
  useMotionValueEvent(share, 'change', place);
  const marked = useTransform(share, (now) => (now.marked ? 1 : 0));
  const up = `rotate(-90 ${String(DIAL_CENTER)} ${String(DIAL_CENTER)})`;
  const width = band.outer - band.inner;
  const ticks = Array.from({ length: band.ticks }, (_, i) => {
    const angle = (i / band.ticks) * Math.PI * 2;
    const [x, y] = [Math.cos(angle), Math.sin(angle)];
    return (
      <line
        key={i}
        x1={DIAL_CENTER + x * (band.inner + 1)}
        y1={DIAL_CENTER + y * (band.inner + 1)}
        x2={DIAL_CENTER + x * (band.outer - 1)}
        y2={DIAL_CENTER + y * (band.outer - 1)}
      />
    );
  });
  return (
    <g className={styles.ring} data-back={back ? '' : undefined} style={{ '--ring': color } as CSSProperties}>
      <mask id={id} maskUnits="userSpaceOnUse" x={0} y={0} width={DIAL} height={DIAL}>
        <g transform={up}>
          <motion.circle
            cx={DIAL_CENTER}
            cy={DIAL_CENTER}
            r={band.middle}
            fill="none"
            stroke="white"
            strokeWidth={width + 4}
            style={{ pathLength: arc }}
          />
        </g>
      </mask>
      <g className={styles.empty}>{ticks}</g>
      <g className={styles.full} mask={`url(#${id})`}>
        {ticks}
      </g>
      <g transform={up}>
        <motion.circle
          className={styles.lap}
          cx={DIAL_CENTER}
          cy={DIAL_CENTER}
          r={band.inner - 4}
          style={{ pathLength: lap, opacity: lapOpacity }}
        />
      </g>
      <motion.g style={{ opacity: marked }}>
        <g ref={marker}>
          <rect
            className={styles.markerEdge}
            x={DIAL_CENTER - 3.5}
            y={DIAL_CENTER - band.outer - 4}
            width={7}
            height={width + 8}
            rx={3.5}
          />
          <rect
            className={styles.marker}
            x={DIAL_CENTER - 1.5}
            y={DIAL_CENTER - band.outer - 2}
            width={3}
            height={width + 4}
            rx={1.5}
          />
        </g>
      </motion.g>
    </g>
  );
}

/** Up to 4 goals as rings of small ticks inside each other, with a list where a row brings its ring forward. */
export function RingDial({ label, title, onPage, rings, enter }: RingDialProps): ReactElement {
  const still = useStaticMotion();
  const uid = svgId(useId());
  const root = useRef<HTMLDivElement | null>(null);
  const width = useChartSize(root);
  const wide = width >= WIDE;
  const [entered] = useState(enter === true && !still);
  const [hovered, setHovered] = useState<string | null>(null);
  const [kept, setKept] = useState<string | null>(null);
  const here = (key: string | null): string | null => (rings.some((ring) => ring.key === key) ? key : null);
  const forward = here(hovered) ?? here(kept);

  const bands = ringBands(rings.length);
  const goals = rings.map((ring) => ringShare(ring.value, ring.max));
  const texts = rings.map((ring, i) => (ring.value === null ? NO_VALUE : percentText(goals[i] * 100)));
  const shares = useMotionValue<readonly number[]>(entered ? goals.map(() => 0) : goals);
  const signature = goals.join(',');
  // Every change sweeps from what is on the dial now, so a second one on the way turns the arc from there.
  useEffect(() => {
    const to = signature.split(',').map(Number);
    const from = shares.get();
    if (still || to.every((share, i) => share === from[i])) {
      shares.set(to);
      return undefined;
    }
    const sweep = animate(0, 1, {
      duration: motionTokens.duration.considered,
      ease: motionTokens.ease.standard,
      onUpdate: (t) => shares.set(to.map((share, i) => (from[i] ?? 0) + (share - (from[i] ?? 0)) * t)),
    });
    return () => sweep.stop();
  }, [signature, shares, still]);

  return (
    <div
      ref={root}
      className={styles.root}
      data-wide={wide ? '' : undefined}
      data-page={onPage === true ? '' : undefined}
      role="group"
      aria-label={label}
    >
      {title !== undefined ? <h4 className={styles.title}>{title}</h4> : null}
      <div className={styles.dial} aria-hidden="true">
        <svg className={styles.svg} viewBox={`0 0 ${String(DIAL)} ${String(DIAL)}`} focusable="false">
          {rings.map((ring, i) => (
            <Ring
              key={ring.key}
              band={bands[i]}
              color={colorOf(i)}
              index={i}
              shares={shares}
              back={forward !== null && forward !== ring.key}
              id={`${uid}-${String(i)}`}
            />
          ))}
        </svg>
        <div className={styles.middle} data-small={!wide || rings.length > 3 ? '' : undefined}>
          {rings.map((ring, i) => (
            <span
              key={ring.key}
              className={styles.percent}
              data-shown={forward === ring.key || rings.length === 1 ? '' : undefined}
            >
              <NumberValue text={texts[i]} countUp={false} />
            </span>
          ))}
        </div>
      </div>
      <div className={styles.list}>
        {rings.map((ring, i) => {
          const full = goals[i] >= 1;
          const words = [
            ring.label,
            fill(CHAT.genui.valueOf, { value: ring.valueText, max: ring.maxText }),
            ring.value === null ? undefined : percentWords(texts[i]),
            full ? CHAT.genui.full : undefined,
          ];
          return (
            <button
              key={ring.key}
              type="button"
              className={styles.row}
              data-back={forward !== null && forward !== ring.key ? '' : undefined}
              data-on={forward === ring.key ? '' : undefined}
              aria-pressed={kept === ring.key}
              aria-label={words.filter((word) => word !== undefined).join(', ')}
              style={{ '--ring': colorOf(i) } as CSSProperties}
              onClick={() => setKept((now) => (now === ring.key ? null : ring.key))}
              onPointerEnter={(event) => {
                if (event.pointerType === 'mouse') setHovered(ring.key);
              }}
              onPointerLeave={() => setHovered(null)}
              onFocus={(event) => {
                if (event.currentTarget.matches(':focus-visible')) setHovered(ring.key);
              }}
              onBlur={() => setHovered(null)}
            >
              <span className={styles.key} />
              <span className={styles.words}>
                <span className={styles.name}>{ring.label}</span>
                <span className={styles.amount}>
                  <NumberValue text={ring.valueText} countUp={false} /> / {ring.maxText}
                </span>
              </span>
              <Check className={styles.check} data-on={full ? '' : undefined} size={14} strokeWidth={2.5} />
              <span className={styles.rowPercent}>
                <NumberValue text={texts[i]} countUp={false} />
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
