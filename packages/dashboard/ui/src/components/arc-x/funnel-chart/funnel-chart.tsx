import {
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
  type ReactElement,
} from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { motionTokens } from '../../arc/motion-tokens';
import { ChartTooltip } from '../chart/chart-tooltip';
import { FloatTip, inside } from '../chart/float-tip';
import { svgId } from '../chart/paths';
import { PlainFigure } from '../chart/plain-figure';
import { stepKey } from '../chart/step-key';
import { useChartSize } from '../chart/use-chart-size';
import { useSprings } from '../chart/use-springs';
import { useStaticMotion } from '../motion/use-static-motion';
import { NumberValue } from '../number-value/number-value';
import { funnelShares, funnelSteps, isLevel, thicknessAt, uprightArea, type FunnelStep } from './funnel';
import styles from './funnel-chart.module.css';

export interface FunnelStage {
  key: string;
  label: string;
  /** At least 0. */
  value: number;
}

export interface FunnelChartProps {
  label: string;
  /** Over the band; an empty string draws no line. */
  unitLine: string;
  /** 2 to 8, top to bottom. */
  stages: readonly FunnelStage[];
  /** A value as it stands beside its stage. */
  formatValue: (value: number) => string;
  /** The same over a level band, short from 10,000. */
  formatShort: (value: number) => string;
  /** A value with its unit. */
  readValue: (value: number) => string;
  /** The band opens from its middle line. */
  enter?: boolean;
}

const LEVEL_AREA = 200;
/** Px between two points of the edge of the band. */
const STEP = 3;
const { spring } = motionTokens;

function ChangeMark({ change }: { change: NonNullable<FunnelStep['change']> }): ReactElement {
  return (
    <>
      <svg className={styles.arrow} width="8" height="8" viewBox="0 0 8 8" data-up={change.up ? '' : undefined}>
        <path d="M4 1v6M1.5 4.5 4 7l2.5-2.5" />
      </svg>
      <NumberValue text={change.text} countUp={false} />
    </>
  );
}

/** One band that gets thinner from stage to stage: level in a wide card, upright in a narrow one. */
export function FunnelChart(props: FunnelChartProps): ReactElement {
  const { stages, readValue } = props;
  const count = stages.length;
  const still = useStaticMotion();
  const clip = `${svgId(useId())}-on`;
  const figure = useRef<HTMLElement | null>(null);
  const rows = useRef<HTMLDivElement | null>(null);
  const bands = useRef<SVGPathElement[]>([]);
  const lens = useRef<SVGRectElement | null>(null);
  const column = useRef<HTMLDivElement | null>(null);
  const width = useChartSize(figure);
  const level = isLevel(width, count);
  const [entered] = useState(props.enter === true && !still);
  const [picked, setPicked] = useState<number | null>(null);
  const active = picked !== null && picked < count ? picked : null;

  // The words of the highest row decide the height of all rows, so it is read from the page.
  const [rowsHeight, setRowsHeight] = useState(count * 60);
  useLayoutEffect(() => {
    const node = rows.current;
    if (level || node === null) return undefined;
    const read = (): void => setRowsHeight(node.offsetHeight);
    read();
    if (typeof ResizeObserver !== 'function') return undefined;
    const observer = new ResizeObserver(read);
    observer.observe(node);
    return () => observer.disconnect();
  }, [level]);

  const values = useMemo(() => stages.map((stage) => stage.value), [stages]);
  const steps = useMemo(() => funnelSteps(values), [values]);
  const shares = useMemo(() => new Map([['band', funnelShares(values)]]), [values]);
  const length = level ? width : rowsHeight;
  const cross = level ? LEVEL_AREA : uprightArea(width);
  const each = length / count;

  useSprings(shares, {
    spring: spring.morph,
    bornSpring: spring.smooth,
    grain: 0.0005,
    born: (_, to) => (entered ? to.map(() => 0) : null),
    paint: (shown) => {
      const band = shown.get('band');
      if (band === undefined) return;
      const near: string[] = [];
      const far: string[] = [];
      const points = Math.ceil(length / STEP);
      for (let i = 0; i <= points; i += 1) {
        const s = Math.min(length, i * STEP);
        const half = thicknessAt(band, s, length, cross) / 2;
        const along = s.toFixed(1);
        const a = (cross / 2 - half).toFixed(2);
        const b = (cross / 2 + half).toFixed(2);
        near.push(level ? `${along} ${a}` : `${a} ${along}`);
        far.push(level ? `${along} ${b}` : `${b} ${along}`);
      }
      const d = `M${near.join('L')}L${far.reverse().join('L')}Z`;
      for (const path of bands.current) path.setAttribute('d', d);
    },
  });

  // The solid piece stands still while nothing is picked: the next pick puts it in its place, then it slides.
  const [slide, setSlide] = useState(0);
  const at = active === null ? null : active * each;
  useSprings(at === null ? null : new Map([['on', [at]]]), {
    spring: spring.morph,
    grain: 0.05,
    jump: `${String(slide)}|${String(each)}`,
    paint: (shown) => {
      const start = (shown.get('on')?.[0] ?? 0).toFixed(2);
      const size = each.toFixed(2);
      const bar = lens.current;
      if (bar !== null) {
        bar.setAttribute('x', level ? start : '0');
        bar.setAttribute('y', level ? '0' : start);
        bar.setAttribute('width', level ? size : String(cross));
        bar.setAttribute('height', level ? String(cross) : size);
      }
      const back = column.current;
      if (back !== null) {
        back.style.transform = level ? `translateX(${start}px)` : `translateY(${start}px)`;
        back.style.width = level ? `${size}px` : '100%';
        back.style.height = level ? '100%' : `${size}px`;
      }
    },
  });
  const pick = (next: number | null, jump: boolean): void => {
    if (next === active) return;
    if (jump || active === null) setSlide((now) => now + 1);
    setPicked(next);
  };

  const onPoint = (event: PointerEvent<HTMLDivElement>): void => {
    const box = event.currentTarget.getBoundingClientRect();
    const along = level ? event.clientX - box.left : event.clientY - box.top;
    pick(Math.min(count - 1, Math.max(0, Math.floor(along / each))), false);
  };
  const onKeyDown = (event: KeyboardEvent): void => {
    const next = stepKey(event.key, active, count);
    if (next === undefined) return;
    event.preventDefault();
    pick(next, true);
  };

  const noteOf = (i: number): string | undefined => {
    const share = steps[i].ofBefore;
    return share === null ? undefined : fill(CHAT.genui.shareOf, { share, name: stages[i - 1].label });
  };
  const reading = (i: number): string => {
    const { change } = steps[i];
    return [
      stages[i].label,
      readValue(stages[i].value),
      noteOf(i),
      change === null ? undefined : fill(change.up ? CHAT.genui.gained : CHAT.genui.lost, { share: change.text }),
    ]
      .filter((part) => part !== undefined)
      .join(', ');
  };
  const plotTop = useRef<HTMLDivElement | null>(null);

  const plot = (
    <div
      ref={plotTop}
      className={styles.plot}
      style={{ width: level ? '100%' : cross, height: level ? cross : length }}
    >
      <svg className={styles.svg} width={level ? length : cross} height={level ? cross : length} aria-hidden="true">
        <clipPath id={clip}>
          <rect ref={lens} />
        </clipPath>
        <path
          ref={(node) => {
            if (node !== null) bands.current[0] = node;
          }}
          className={styles.band}
        />
        <path
          ref={(node) => {
            if (node !== null) bands.current[1] = node;
          }}
          className={styles.solid}
          clipPath={`url(#${clip})`}
        />
      </svg>
    </div>
  );

  return (
    <PlainFigure
      figureRef={figure}
      label={props.label}
      unitLine={props.unitLine}
      table={{
        head: [props.label, CHAT.genui.value, CHAT.genui.ofFirst, CHAT.genui.ofBefore],
        rows: stages.map((stage, i) => ({
          key: stage.key,
          cells: [stage.label, readValue(stage.value), steps[i].ofFirst ?? '', steps[i].ofBefore ?? ''],
        })),
      }}
    >
      <div
        className={styles.area}
        data-level={level ? '' : undefined}
        data-picked={active === null ? undefined : ''}
        role="slider"
        tabIndex={0}
        aria-label={props.label}
        aria-orientation={level ? 'horizontal' : 'vertical'}
        aria-valuemin={0}
        aria-valuemax={count - 1}
        aria-valuenow={active ?? 0}
        aria-valuetext={reading(active ?? 0)}
        onPointerMove={onPoint}
        onPointerDown={onPoint}
        onPointerLeave={() => pick(null, false)}
        onKeyDown={onKeyDown}
        onBlur={() => pick(null, false)}
      >
        <div ref={column} className={styles.column} />
        {level ? null : plot}
        <div
          ref={rows}
          className={styles.words}
          style={level ? { gridTemplateColumns: `repeat(${String(count)}, minmax(0, 1fr))` } : undefined}
          aria-hidden="true"
        >
          {stages.map((stage, i) => (
            <div key={stage.key} className={styles.stage} data-on={active === i ? '' : undefined}>
              <span className={styles.name}>{stage.label}</span>
              <span className={styles.numbers}>
                <span className={styles.value}>
                  <NumberValue text={(level ? props.formatShort : props.formatValue)(stage.value)} countUp={false} />
                </span>
                {steps[i].ofFirst !== null ? (
                  <span className={styles.share}>
                    <NumberValue text={steps[i].ofFirst} countUp={false} />
                  </span>
                ) : null}
              </span>
            </div>
          ))}
        </div>
        {level ? plot : null}
        <div className={styles.changes} style={level ? undefined : { left: cross }} aria-hidden="true">
          {steps.map((step, i) => {
            if (step.change === null) return null;
            const place = `${String((i / count) * 100)}%`;
            return (
              <span key={stages[i].key} className={styles.change} style={level ? { left: place } : { top: place }}>
                <ChangeMark change={step.change} />
              </span>
            );
          })}
        </div>
        {level && active !== null ? (
          <FloatTip
            place={(tipWidth, tipHeight) => {
              const middle = (active + 0.5) * each;
              const half = each / 2 - 6;
              const left = middle + half + tipWidth <= width ? middle + half : middle - half - tipWidth;
              const top = plotTop.current?.offsetTop ?? 0;
              return { left: inside(left, tipWidth, width), top: top + (cross - tipHeight) / 2 };
            }}
          >
            <ChartTooltip
              title={stages[active].label}
              value={readValue(stages[active].value)}
              sub={noteOf(active)}
              rows={[]}
            />
          </FloatTip>
        ) : null}
      </div>
    </PlainFigure>
  );
}
