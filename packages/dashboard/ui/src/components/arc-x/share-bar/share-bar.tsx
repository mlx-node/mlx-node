import { AnimatePresence, motion } from 'motion/react';
import { useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactElement } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { NO_VALUE } from '../../../lib/format';
import { motionTokens } from '../../arc/motion-tokens';
import { LegendKey } from '../chart/chart-legend';
import { PlainFigure } from '../chart/plain-figure';
import { stepKey } from '../chart/step-key';
import { useChartSize } from '../chart/use-chart-size';
import { useSprings, type Vectors } from '../chart/use-springs';
import { useTextSizes } from '../chart/use-text-sizes';
import { useStaticMotion } from '../motion/use-static-motion';
import { NumberValue } from '../number-value/number-value';
import { shareAt, shareEdges, shareLabel, sharesOf, shareTexts, shareWidths } from './share';
import styles from './share-bar.module.css';

export interface SharePart {
  key: string;
  label: string;
  value: number | null;
}

export interface ShareBarProps {
  label: string;
  /** Over the bar; an empty string draws no line. */
  unitLine: string;
  parts: readonly SharePart[];
  /** A value as it stands in a row. */
  formatValue: (value: number) => string;
  /** A value with its unit, for reading aloud. */
  readValue: (value: number) => string;
}

/** From this width the list has two columns and the readout stands at the end. */
const WIDE = 541;
const INSET = 10;
const EDGE = 3;
const RISE = 6;

/** Past the eighth hue two greys take turns, so two neighbors always differ. */
function colorOf(index: number): string {
  if (index < 8) return `var(--model-${String(index + 1)})`;
  return index % 2 === 0 ? 'var(--model-other)' : 'color-mix(in oklab, var(--model-other) 55%, var(--surface))';
}

interface SegmentNodes {
  part: HTMLSpanElement;
  edge: HTMLSpanElement;
  label: HTMLSpanElement;
}

/** One bar of 100% cut into parts, a readout over it and a list of every part under it. */
export function ShareBar(props: ShareBarProps): ReactElement {
  const { parts, formatValue, readValue } = props;
  const still = useStaticMotion();
  const figure = useRef<HTMLElement | null>(null);
  const probe = useRef<HTMLDivElement | null>(null);
  const segments = useRef(new Map<string, SegmentNodes>());
  const width = useChartSize(figure);
  const wide = width >= WIDE;
  const [picked, setPicked] = useState<number | null>(null);

  const shares = useMemo(() => sharesOf(parts.map((part) => part.value)), [parts]);
  const texts = useMemo(() => shareTexts(shares), [shares]);
  const total = parts.reduce((sum, part) => sum + (part.value !== null && part.value > 0 ? part.value : 0), 0);
  const active = picked !== null && (shares[picked] ?? 0) > 0 ? picked : null;
  const pickable = shares.flatMap((share, i) => (share > 0 ? [i] : []));

  const signature = parts.map((part, i) => `${part.label}\u0000${texts[i]}`).join('\u0001');
  const sizes = useTextSizes(probe, signature);
  const nameWidth = (i: number): number => sizes?.byKey.get(`n${String(i)}`)?.width ?? 0;
  const shareWidth = (i: number): number => sizes?.byKey.get(`s${String(i)}`)?.width ?? 0;
  const fit = active === null ? 0 : (nameWidth(active) + shareWidth(active) + 30) / width;
  const edges = shareEdges(shareWidths(shares, active, fit));
  const modes = edges.map(([start, end], i) => shareLabel((end - start) * width, nameWidth(i), shareWidth(i)));

  const target = new Map(parts.map((part, i) => [part.key, edges[i]] as const));
  const paint = (shown: Vectors): void => {
    for (const [key, [start, end]] of shown) {
      const nodes = segments.current.get(key);
      if (nodes === undefined) continue;
      // 1 px from each side of a border inside the bar, none at the ends of the bar.
      const left = Math.min(1, start * width);
      const right = Math.min(1, (1 - end) * width);
      nodes.part.style.clipPath = `inset(0 calc(${((1 - end) * 100).toFixed(3)}% + ${right.toFixed(2)}px) 0 calc(${(start * 100).toFixed(3)}% + ${left.toFixed(2)}px) round 4px)`;
      nodes.edge.style.transform = `translateX(${(end * width - right - EDGE).toFixed(2)}px)`;
      nodes.edge.style.opacity = String(Math.max(0, Math.min(1, ((end - start) * width - 4) / 6)));
      nodes.label.style.transform = `translateX(${(start * width + INSET).toFixed(2)}px)`;
    }
  };
  useSprings(target, { spring: motionTokens.spring.smooth, grain: 0.0001, jump: width, paint });

  const reading = (i: number): string => `${parts[i].label}, ${texts[i]}, ${readValue(parts[i].value ?? 0)}`;
  const onKeyDown = (event: KeyboardEvent): void => {
    const at = active === null ? null : pickable.indexOf(active);
    const next = stepKey(event.key, at, pickable.length);
    if (next === undefined) return;
    event.preventDefault();
    setPicked(next === null ? null : pickable[next]);
  };
  const onPoint = (event: { currentTarget: HTMLElement; clientX: number }): void => {
    const box = event.currentTarget.getBoundingClientRect();
    const at = shareAt(shares, (event.clientX - box.left) / box.width);
    if (at !== null && at !== picked) setPicked(at);
  };
  const read = active ?? pickable[0];
  const fade = { duration: still ? motionTokens.duration.instant : motionTokens.duration.fast };

  return (
    <PlainFigure
      figureRef={figure}
      label={props.label}
      unitLine={props.unitLine}
      table={{
        head: [props.label, CHAT.genui.value, CHAT.genui.share],
        rows: parts.map((part, i) => ({
          key: part.key,
          cells: [part.label, part.value === null ? NO_VALUE : readValue(part.value), texts[i]],
        })),
      }}
    >
      <div className={styles.readout} data-wide={wide ? '' : undefined} aria-hidden="true">
        <AnimatePresence initial={false}>
          <motion.span
            key={active === null ? '' : parts[active].key}
            className={styles.line}
            initial={still ? { opacity: 0 } : { opacity: 0, y: RISE, filter: `blur(${motionTokens.blur.subtle}px)` }}
            animate={{ opacity: 1, y: 0, filter: 'blur(0px)', transitionEnd: { filter: 'none' } }}
            exit={still ? { opacity: 0 } : { opacity: 0, y: -RISE, filter: `blur(${motionTokens.blur.subtle}px)` }}
            transition={still ? fade : { ...motionTokens.spring.snappy, opacity: fade }}
          >
            {active === null ? (
              <>
                <span className={styles.lineName}>{CHAT.genui.total}</span>
                <span className={styles.lineLead}>
                  <NumberValue text={formatValue(total)} countUp={false} />
                </span>
              </>
            ) : (
              <>
                <LegendKey kind="square" color={colorOf(active)} />
                <span className={styles.lineName}>{parts[active].label}</span>
                <span className={styles.lineLead}>
                  <NumberValue text={texts[active]} countUp={false} />
                </span>
                <span className={styles.lineValue}>
                  <NumberValue text={formatValue(parts[active].value ?? 0)} countUp={false} />
                </span>
              </>
            )}
          </motion.span>
        </AnimatePresence>
      </div>
      <div
        className={styles.bar}
        data-picked={active === null ? undefined : ''}
        role="slider"
        tabIndex={0}
        aria-label={props.label}
        aria-orientation="horizontal"
        aria-valuemin={0}
        aria-valuemax={Math.max(0, pickable.length - 1)}
        aria-valuenow={read === undefined ? 0 : pickable.indexOf(read)}
        aria-valuetext={read === undefined ? `${CHAT.genui.total} ${readValue(total)}` : reading(read)}
        onPointerMove={onPoint}
        onPointerDown={onPoint}
        onPointerLeave={() => setPicked(null)}
        onKeyDown={onKeyDown}
        onBlur={() => setPicked(null)}
      >
        {parts.map((part, i) => (
          <span
            key={part.key}
            ref={(node) => {
              const [edge, label] = node?.children ?? [];
              if (node === null) segments.current.delete(part.key);
              else segments.current.set(part.key, { part: node, edge, label } as SegmentNodes);
            }}
            className={styles.part}
            data-on={active === i ? '' : undefined}
            style={{ '--hue': colorOf(i) } as CSSProperties}
          >
            <span className={styles.edge} />
            <span className={styles.inside} data-shown={modes[i] === 'none' ? undefined : ''}>
              <motion.span
                className={styles.insideName}
                initial={false}
                animate={
                  modes[i] === 'full'
                    ? { opacity: 1, width: 'auto', marginRight: 5 }
                    : { opacity: 0, width: 0, marginRight: 0 }
                }
                transition={still ? { duration: 0 } : motionTokens.spring.morph}
              >
                {part.label}
              </motion.span>
              <NumberValue text={texts[i]} countUp={false} />
            </span>
          </span>
        ))}
        <div ref={probe} className={styles.probe} aria-hidden="true">
          {parts.map((part, i) => (
            <span key={part.key}>
              <span className={styles.probeName} data-size={`n${String(i)}`}>
                {part.label}
              </span>
              <span data-size={`s${String(i)}`}>{texts[i]}</span>
            </span>
          ))}
        </div>
      </div>
      <div className={styles.list} data-wide={wide ? '' : undefined} aria-hidden="true">
        {parts.map((part, i) => (
          <div
            key={part.key}
            className={styles.row}
            data-on={active === i ? '' : undefined}
            onPointerEnter={() => setPicked(shares[i] > 0 ? i : null)}
            onPointerLeave={() => setPicked(null)}
          >
            <span className={styles.rowKey}>
              <LegendKey kind="square" color={colorOf(i)} />
            </span>
            <span className={styles.rowName}>{part.label}</span>
            <span className={styles.rowValue}>
              <NumberValue text={part.value === null ? null : formatValue(part.value)} countUp={false} />
            </span>
            <span className={styles.rowShare}>
              <NumberValue text={texts[i]} countUp={false} />
            </span>
          </div>
        ))}
      </div>
    </PlainFigure>
  );
}
