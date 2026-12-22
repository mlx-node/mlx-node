import { motion } from 'motion/react';
import {
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent,
  type ReactElement,
} from 'react';

import { motionTokens } from '../../arc/motion-tokens';
import { ChartLegend } from '../chart/chart-legend';
import { ChartTooltip } from '../chart/chart-tooltip';
import { FloatTip, inside } from '../chart/float-tip';
import { PlainFigure } from '../chart/plain-figure';
import { stepKey } from '../chart/step-key';
import { useChartSize } from '../chart/use-chart-size';
import { useSprings, type Vectors } from '../chart/use-springs';
import { useTextSizes, type TextSize } from '../chart/use-text-sizes';
import { useStaticMotion } from '../motion/use-static-motion';
import {
  axisWay,
  labelPoint,
  labelRoom,
  labelSide,
  labelTop,
  nearestAxis,
  radarBox,
  radarShares,
  webSize,
  type Point,
} from './radar';
import styles from './radar-chart.module.css';

export interface RadarProfile {
  key: string;
  label: string;
  /** One value for each axis. */
  values: readonly (number | null)[];
}

export interface RadarChartProps {
  label: string;
  /** The scale, "0 to 10". */
  unitLine: string;
  /** 3 to 8. */
  axes: readonly string[];
  /** 1 to 3. */
  profiles: readonly RadarProfile[];
  /** The top of every axis. */
  max: number;
  /** A value with its unit. */
  readValue: (value: number) => string;
  /** The web fades in and the shapes open from the center. */
  enter?: boolean;
}

const RINGS = 5;
const SIDE_MOST = 160;
const MIDDLE_MOST = 120;
/** From this width the tip stands outside the web. */
const WIDE = 480;
const TIP_GAP = 6;
const { spring } = motionTokens;

/** The end of the way of the markers from axis to axis. */
const ARRIVED: readonly number[] = [1];

const colorOf = (index: number): string => `var(--model-${String(index + 1)})`;

function wordsOf(text: string): string[] {
  return text.split(' ').filter((word) => word !== '');
}

/** 1 to 3 profiles on one web of 3 to 8 axes. */
export function RadarChart(props: RadarChartProps): ReactElement {
  const { axes, profiles, max, readValue } = props;
  const count = axes.length;
  const still = useStaticMotion();
  const figure = useRef<HTMLElement | null>(null);
  const probe = useRef<HTMLDivElement | null>(null);
  const labels = useRef<(HTMLSpanElement | null)[]>([]);
  const shapes = useRef(new Map<string, SVGPathElement>());
  const markers = useRef(new Map<string, SVGCircleElement>());
  const width = useChartSize(figure);
  const [entered] = useState(props.enter === true && !still);
  const [active, setActive] = useState<number | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [kept, setKept] = useState<string | null>(null);
  const here = (key: string | null): string | null => (profiles.some((one) => one.key === key) ? key : null);
  const forward = profiles.length > 1 ? (here(hovered) ?? here(kept)) : null;
  const axis = active !== null && active < count ? active : null;

  const sides = axes.map((_, i) => labelSide(i, count));
  const sideWords = [...new Set(axes.flatMap((label, i) => (sides[i] === 'middle' ? [] : wordsOf(label))))];
  const words = useTextSizes(probe, sideWords.join('\u0000'));
  const longest = Math.max(0, ...Array.from(words?.byKey.values() ?? [], (size) => size.width));
  const radius = webSize(width, labelRoom(longest)) / 2;

  // The labels wrap in the room beside the web, so their heights are known after they are laid out.
  const [heights, setHeights] = useState<readonly TextSize[]>([]);
  useLayoutEffect(() => {
    const next = axes.map((_, i) => ({
      width: labels.current[i]?.offsetWidth ?? 0,
      height: labels.current[i]?.offsetHeight ?? 0,
    }));
    const same =
      next.length === heights.length &&
      next.every((size, i) => size.width === heights[i].width && size.height === heights[i].height);
    if (!same) setHeights(next);
  });
  const sizeOf = (i: number): TextSize => heights[i] ?? { width: 0, height: 0 };
  const box = radarBox(
    radius,
    axes.map((_, i) => sizeOf(i).height),
  );
  const center: Point = { x: width / 2, y: box.center };
  const at = (i: number, share: number): Point => {
    const way = axisWay(i, count);
    return { x: center.x + way.x * radius * share, y: center.y + way.y * radius * share };
  };
  const outline = (shares: (i: number) => number): string =>
    `M${axes
      .map((_, i) => {
        const p = at(i, shares(i));
        return `${p.x.toFixed(2)} ${p.y.toFixed(2)}`;
      })
      .join('L')}Z`;

  const target = useMemo(
    () => new Map(profiles.map((profile) => [profile.key, radarShares(profile.values, max)] as const)),
    [profiles, max],
  );
  const live = useRef<{ shapes: Vectors; travel: number; from: ReadonlyMap<string, Point> }>({
    shapes: target,
    travel: 1,
    from: new Map(),
  });
  const paintShapes = (): void => {
    for (const [key, shares] of live.current.shapes) {
      const shape = shapes.current.get(key);
      if (shape === undefined) continue;
      shape.setAttribute(
        'd',
        outline((i) => shares[i] ?? 0),
      );
      shape.style.visibility = shares.some((share) => share > 0) ? '' : 'hidden';
    }
  };
  /** A marker rides its shape; on the way to another axis it goes there from where it was. */
  const spotOf = (key: string, on: number): Point => {
    const to = at(on, live.current.shapes.get(key)?.[on] ?? 0);
    const from = live.current.from.get(key);
    const t = live.current.travel;
    return from === undefined ? to : { x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t };
  };
  const paintMarkers = (): void => {
    if (axis === null) return;
    for (const [key, marker] of markers.current) {
      const spot = spotOf(key, axis);
      marker.setAttribute('cx', spot.x.toFixed(2));
      marker.setAttribute('cy', spot.y.toFixed(2));
    }
  };
  useSprings(target, {
    spring: spring.morph,
    bornSpring: spring.smooth,
    grain: 0.0005,
    born: (_, to, first) => (first && !entered ? null : to.map(() => 0)),
    paint: (shown) => {
      live.current.shapes = shown;
      paintShapes();
      paintMarkers();
    },
  });

  const [trip, setTrip] = useState(0);
  const travel = String(trip);
  useSprings(new Map([[travel, ARRIVED]]), {
    spring: spring.snappy,
    grain: 0.001,
    born: (_, __, first) => (first ? null : [0]),
    paint: (shown) => {
      live.current.travel = shown.get(travel)?.[0] ?? 1;
      paintMarkers();
    },
  });
  const pick = (next: number | null): void => {
    if (next === axis) return;
    if (axis !== null && next !== null) {
      live.current.from = new Map(profiles.map((profile) => [profile.key, spotOf(profile.key, axis)]));
      live.current.travel = 0;
      setTrip((now) => now + 1);
    } else {
      live.current.from = new Map();
    }
    setActive(next);
  };

  const onPoint = (event: PointerEvent<HTMLDivElement>): void => {
    const rect = event.currentTarget.getBoundingClientRect();
    const next = nearestAxis(event.clientX - rect.left - center.x, event.clientY - rect.top - center.y, count, radius);
    if (next !== null) pick(next);
  };
  const onKeyDown = (event: KeyboardEvent): void => {
    const next = stepKey(event.key, axis, count, true);
    if (next === undefined) return;
    event.preventDefault();
    pick(next);
  };

  const rowsOf = (i: number): { profile: RadarProfile; index: number; value: number }[] =>
    profiles
      .map((profile, index) => ({ profile, index, value: profile.values[i] ?? 0 }))
      .sort((a, b) => b.value - a.value || a.index - b.index);
  const reading = (i: number): string =>
    `${axes[i]}: ${rowsOf(i)
      .map((row) => `${row.profile.label} ${readValue(row.value)}`)
      .join(', ')}`;

  const placeTip = (i: number, tipWidth: number, tipHeight: number): { left: number; top: number } => {
    const way = axisWay(i, count);
    const acrossCenter = {
      left: inside(center.x - way.x * radius * 0.55 - tipWidth / 2, tipWidth, width),
      top: inside(center.y - way.y * radius * 0.55 - tipHeight / 2, tipHeight, box.height),
    };
    if (width < WIDE) return acrossCenter;
    const size = sizeOf(i);
    const near = labelPoint(i, count, radius);
    const top = center.y + labelTop(i, count, radius, size.height);
    const beside = top + size.height / 2 - tipHeight / 2;
    const right = center.x + near.x + (sides[i] === 'middle' ? size.width / 2 : size.width) + TIP_GAP * 2;
    if (sides[i] === 'middle') {
      // The label stands in the middle: a tip that does not fit after it does not fit before it.
      if (right + tipWidth > width) return acrossCenter;
      return { left: right, top: inside(beside, tipHeight, box.height) };
    }
    const fits = (y: number): boolean => y >= 0 && y + tipHeight <= box.height;
    const over = top - TIP_GAP - tipHeight;
    const under = top + size.height + TIP_GAP;
    const left = inside(sides[i] === 'start' ? center.x + near.x : center.x + near.x - tipWidth, tipWidth, width);
    const first = way.y < 0 ? over : under;
    if (fits(first)) return { left, top: first };
    // No room there: past the label on its line, else on its other side.
    const past = sides[i] === 'start' ? right : center.x + near.x - size.width - TIP_GAP * 2 - tipWidth;
    if (past >= 0 && past + tipWidth <= width) return { left: past, top: inside(beside, tipHeight, box.height) };
    return { left, top: inside(way.y < 0 ? under : over, tipHeight, box.height) };
  };

  return (
    <PlainFigure
      figureRef={figure}
      label={props.label}
      unitLine={props.unitLine}
      legend={
        profiles.length > 1 ? (
          <ChartLegend
            label={props.label}
            items={profiles.map((profile, i) => ({
              key: profile.key,
              label: profile.label,
              color: colorOf(i),
              kind: 'square',
              toggle: true,
              kept: kept === profile.key,
            }))}
            onToggle={(key) => setKept((now) => (now === key ? null : key))}
            onHover={setHovered}
          />
        ) : null
      }
      table={{
        head: [props.label, ...profiles.map((profile) => profile.label)],
        rows: axes.map((label, i) => ({
          key: String(i),
          cells: [label, ...profiles.map((profile) => readValue(profile.values[i] ?? 0))],
        })),
      }}
    >
      <div
        className={styles.plot}
        style={{ height: box.height }}
        data-picked={axis === null ? undefined : ''}
        role="slider"
        tabIndex={0}
        aria-label={props.label}
        aria-orientation="horizontal"
        aria-valuemin={0}
        aria-valuemax={count - 1}
        aria-valuenow={axis ?? 0}
        aria-valuetext={reading(axis ?? 0)}
        onPointerMove={onPoint}
        onPointerDown={onPoint}
        onPointerLeave={() => pick(null)}
        onKeyDown={onKeyDown}
        onBlur={() => pick(null)}
      >
        <svg className={styles.svg} width={width} height={box.height} aria-hidden="true" focusable="false">
          <motion.g initial={entered ? { opacity: 0 } : false} animate={{ opacity: 1 }} transition={spring.smooth}>
            {Array.from({ length: RINGS }, (_, ring) => (
              <path key={ring} className={styles.ring} d={outline(() => (ring + 1) / RINGS)} />
            ))}
            {axes.map((_, i) => {
              const end = at(i, 1);
              return (
                <line
                  key={i}
                  className={styles.spoke}
                  data-on={axis === i ? '' : undefined}
                  x1={center.x}
                  y1={center.y}
                  x2={end.x}
                  y2={end.y}
                />
              );
            })}
          </motion.g>
          {profiles.map((profile, i) => (
            <g
              key={profile.key}
              className={styles.profile}
              style={{ '--hue': colorOf(i) } as CSSProperties}
              data-first={i === 0 ? '' : undefined}
              data-forward={forward === profile.key ? '' : undefined}
              data-back={forward !== null && forward !== profile.key ? '' : undefined}
            >
              <path
                ref={(node) => {
                  if (node === null) shapes.current.delete(profile.key);
                  else shapes.current.set(profile.key, node);
                }}
                className={styles.shape}
              />
              {(target.get(profile.key) ?? []).every((share) => share === 0) ? (
                <circle className={styles.none} cx={center.x} cy={center.y} r={2} />
              ) : null}
            </g>
          ))}
          {profiles.map((profile, i) => (
            <circle
              key={profile.key}
              ref={(node) => {
                if (node === null) markers.current.delete(profile.key);
                else markers.current.set(profile.key, node);
              }}
              className={styles.marker}
              data-back={forward !== null && forward !== profile.key ? '' : undefined}
              style={{ fill: colorOf(i) }}
              r={4.5}
            />
          ))}
        </svg>
        {axes.map((label, i) => {
          const near = labelPoint(i, count, radius);
          const side = sides[i];
          const x = center.x + near.x;
          const style: CSSProperties = {
            top: center.y + labelTop(i, count, radius, sizeOf(i).height),
            left: side === 'middle' ? x : side === 'start' ? x : undefined,
            right: side === 'end' ? width - x : undefined,
            maxWidth: side === 'middle' ? MIDDLE_MOST : Math.min(SIDE_MOST, side === 'start' ? width - x : x),
          };
          return (
            <span
              key={i}
              ref={(node) => {
                labels.current[i] = node;
              }}
              className={styles.label}
              data-side={side}
              data-on={axis === i ? '' : undefined}
              style={style}
              aria-hidden="true"
            >
              {label}
            </span>
          );
        })}
        <div ref={probe} className={styles.probe} aria-hidden="true">
          {sideWords.map((word) => (
            <span key={word} data-size={word}>
              {word}
            </span>
          ))}
        </div>
        {axis !== null ? (
          <FloatTip place={(tipWidth, tipHeight) => placeTip(axis, tipWidth, tipHeight)}>
            <ChartTooltip
              title={axes[axis]}
              rows={rowsOf(axis).map((row) => ({
                key: row.profile.key,
                label: row.profile.label,
                value: readValue(row.value),
                kind: 'square',
                color: colorOf(row.index),
              }))}
            />
          </FloatTip>
        ) : null}
      </div>
    </PlainFigure>
  );
}
