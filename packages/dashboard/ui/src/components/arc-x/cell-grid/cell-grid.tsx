import { ChevronRight } from 'lucide-react';
import {
  Fragment,
  useId,
  useRef,
  useState,
  type CSSProperties,
  type ReactElement,
  type ReactNode,
  type TransitionEvent,
} from 'react';

import { cn } from '../../../lib/cn';
import { formatNumber, formatPercent } from '../../../lib/format';
import { Tooltip } from '../../arc/tooltip/tooltip';
import { useEntrance } from '../motion/use-entrance';
import { useStaticMotion } from '../motion/use-static-motion';
import { SwapText } from '../swap-text/swap-text';
import { cellCounts } from './cell-counts';
import styles from './cell-grid.module.css';

export interface CellSegment {
  key: string;
  label: string;
  /** In capacity units (blocks). */
  value: number;
  /** CSS color expression. */
  color: string;
  pattern?: 'solid' | 'hatch';
  /** An estimate: the legend draws `~` (read as "about"), and the grid's name says "about". */
  approx?: boolean;
  /** What the part holds: sizes under its legend row, shown when the row is opened; no cells of their own. */
  rows?: readonly CellSubRow[];
}

export interface CellSubRow {
  key: string;
  label: string;
  value: number;
  approx?: boolean;
}

export interface CellGridProps {
  /** "KV block pool, qwen3.6-27b" */
  label: string;
  /** 0 or less -> empty state. */
  capacity: number;
  /** Drawn in order from the first cell; the rest is free. */
  segments: readonly CellSegment[];
  /** Units inside the free part that are promised. Drawn as outlined cells at the END of the grid. */
  reserved?: { value: number; label: string };
  /** A level drawn as a dashed line after that many units. */
  threshold?: { value: number; label: string };
  /** { one: 'block', other: 'blocks' } */
  unit: { one: string; other: string };
  /** Default "Free". */
  freeLabel?: string;
  /** The free value is an estimate, as `CellSegment.approx`. */
  freeApprox?: boolean;
  /** CSS color of free cells and the free key; free cells past the threshold get half of it. */
  freeColor?: string;
  /** Default 20. */
  columns?: number;
  /** Default 10. */
  rows?: number;
  /** Default formatNumber. */
  formatValue?: (value: number) => string;
  /** The cell size. Default: one decimal under 10, else a rounded number. */
  formatCell?: (perCell: number) => string;
  /** Default formatPercent. */
  formatShare?: (fraction: number) => string;
  /** Default 'below'. 'beside': legend right of the grid; under it when this box is narrower than 28rem. */
  legend?: 'below' | 'beside';
  /** Lines after the legend (and after the threshold key when it sits there). */
  legendNote?: ReactNode;
  /** Default 'below'. 'tooltip': the cell size shows on grid hover and ends the grid's accessible name. */
  caption?: 'below' | 'tooltip';
  /** Default 'caption'. 'legend': the threshold key is the last, non-interactive legend line. */
  thresholdKey?: 'caption' | 'legend';
  /** Segment keys whose cells dim once, one after another in grid order, and stay dim. A lit legend row wins. */
  busy?: readonly string[];
  emptyLabel?: string;
  className?: string;
}

const FREE = 'free';
const RESERVED = 'reserved';

interface CellLayout {
  kinds: string[];
  counts: number[];
  reservedCells: number;
  /** First cell past the threshold, in 1..cells-1; null = no line. */
  thresholdEdge: number | null;
}

function layoutCells(props: CellGridProps, cells: number): CellLayout {
  const counts = cellCounts(
    props.capacity,
    props.segments.map((segment) => segment.value),
    cells,
  );
  const kinds: string[] = [];
  props.segments.forEach((segment, index) => {
    for (let i = 0; i < counts[index]; i += 1) kinds.push(segment.key);
  });
  const free = cells - kinds.length;
  const reservedCells =
    props.reserved === undefined || props.capacity <= 0
      ? 0
      : Math.min(free, Math.max(0, Math.round((props.reserved.value / props.capacity) * cells)));
  for (let i = 0; i < free - reservedCells; i += 1) kinds.push(FREE);
  for (let i = 0; i < reservedCells; i += 1) kinds.push(RESERVED);
  const threshold = props.threshold;
  const thresholdEdge =
    threshold === undefined || threshold.value <= 0 || threshold.value >= props.capacity || cells < 2
      ? null
      : Math.min(cells - 1, Math.max(1, Math.round((threshold.value / props.capacity) * cells)));
  return { kinds, counts, reservedCells, thresholdEdge };
}

interface WaveState {
  kinds: readonly string[];
  /** Order of each changed cell in the last data change (grid order); -1 = unchanged. */
  ranks: readonly number[];
}

interface BusyState {
  key: string | null;
  /**
   * The staggered dim is playing; off once it ends or a row is lit, on a mount that is already busy, and when the busy
   * kind had no cells drawn before the key changed.
   */
  wave: boolean;
}

/** A capacity as a fixed grid of cells filled by category; cells take their kind in a wave. */
export function CellGrid(props: CellGridProps): ReactElement {
  const ref = useRef<HTMLDivElement | null>(null);
  const baseId = useId();
  const [opened, setOpened] = useState<ReadonlySet<string>>(() => new Set());
  const entrance = useEntrance(ref);
  const staticMotion = useStaticMotion();
  const [dim, setDim] = useState<string | null>(null);
  const columns = props.columns ?? 20;
  const rows = props.rows ?? 10;
  const cells = columns * rows;
  const format = props.formatValue ?? ((value: number) => formatNumber(value));
  const empty = props.capacity <= 0;
  const layout = layoutCells(props, cells);
  const [wave, setWave] = useState<WaveState>({ kinds: layout.kinds, ranks: layout.kinds.map(() => -1) });
  if (wave.kinds.join(',') !== layout.kinds.join(',')) {
    let rank = 0;
    const ranks = layout.kinds.map((kind, index) => (wave.kinds[index] === kind ? -1 : rank++));
    setWave({ kinds: layout.kinds, ranks });
  }
  const ranks = wave.kinds.join(',') === layout.kinds.join(',') ? wave.ranks : layout.kinds.map(() => -1);

  const busyKinds: readonly string[] = props.busy ?? [];
  const busyKey = busyKinds.length === 0 ? null : busyKinds.join(' ');
  const busyCells = layout.kinds.filter((kind) => busyKinds.includes(kind)).length;
  const [busy, setBusy] = useState<BusyState>({ key: busyKey, wave: false });
  if (busy.key !== busyKey) {
    // `wave.kinds` is still the last drawn layout here: cells that only now take a busy kind dim at once.
    const drawn = busyKinds.some((kind) => wave.kinds.includes(kind));
    setBusy({ key: busyKey, wave: drawn && busyCells > 0 && dim === null && !staticMotion });
  }
  const light = (key: string | null): void => {
    setDim(key);
    if (key !== null) setBusy((current) => (current.wave ? { key: current.key, wave: false } : current));
  };
  const onTransitionEnd = (event: TransitionEvent<HTMLDivElement>): void => {
    if (!busy.wave || event.propertyName !== 'opacity') return;
    const target = event.target;
    if (target instanceof Element && target.hasAttribute('data-busy-last')) {
      setBusy((current) => (current.wave ? { key: current.key, wave: false } : current));
    }
  };

  const freeUnits = Math.max(
    0,
    props.capacity -
      props.segments.reduce((sum, segment) => sum + Math.max(0, segment.value), 0) -
      (props.reserved?.value ?? 0),
  );
  const unitWord = (value: number): string => (value === 1 ? props.unit.one : props.unit.other);
  const formatShare = props.formatShare ?? formatPercent;
  const shareOf = (value: number): string =>
    props.capacity > 0 ? formatShare(value / props.capacity) : formatPercent(null);
  const entries = [
    ...props.segments.map((segment) => ({
      key: segment.key,
      label: segment.label,
      value: segment.value,
      color: segment.color,
      pattern: segment.pattern,
      approx: segment.approx === true,
      rows: segment.rows ?? [],
    })),
    ...(props.reserved !== undefined
      ? [
          {
            key: RESERVED,
            label: props.reserved.label,
            value: props.reserved.value,
            color: undefined,
            pattern: undefined,
            approx: false,
            rows: [],
          },
        ]
      : []),
    {
      key: FREE,
      label: props.freeLabel ?? 'Free',
      value: freeUnits,
      color: undefined,
      pattern: undefined,
      approx: props.freeApprox === true,
      rows: [],
    },
  ];
  const perCell = props.capacity / cells;
  const perCellText =
    props.formatCell !== undefined
      ? props.formatCell(perCell)
      : perCell < 10
        ? String(Math.round(perCell * 10) / 10)
        : formatNumber(Math.round(perCell));
  const cellSize = `${perCellText} ${perCell === 1 ? props.unit.one : props.unit.other}`;
  const tooltip = props.caption === 'tooltip';
  const description = [
    props.label,
    ...entries.map(
      (row) =>
        `${row.label} ${row.approx ? 'about ' : ''}${format(row.value)} ${unitWord(row.value)}, ${shareOf(row.value)}`,
    ),
    ...(tooltip ? [`each cell is ${cellSize}`] : []),
  ].join('; ');
  const colorOf = new Map(props.segments.map((segment) => [segment.key, segment]));
  const edge = layout.thresholdEdge;
  const threshold = edge !== null ? (props.threshold ?? null) : null;
  const thresholdRow = edge === null ? null : Math.floor((edge - 1) / columns);
  const notch = edge === null || thresholdRow === null ? 0 : ((edge - thresholdRow * columns) / columns) * 100;
  const keyInLegend = props.thresholdKey === 'legend';
  const beside = props.legend === 'beside';

  let busyRank = 0;
  const grid = empty ? (
    <div className={styles.emptyBox} role="img" aria-label={`${props.label}: ${props.emptyLabel ?? 'no capacity'}`}>
      {props.emptyLabel ?? 'Nothing to show'}
    </div>
  ) : (
    <div className={styles.grid} role="img" aria-label={description}>
      {layout.kinds.map((kind, index) => {
        const segment = colorOf.get(kind);
        const isBusy = busyKinds.includes(kind);
        const rank = isBusy ? busyRank++ : -1;
        const style = {
          '--i': index,
          '--j': Math.max(0, ranks[index] ?? 0),
          ...(segment !== undefined ? { '--c': segment.color } : {}),
          ...(isBusy ? { '--k': rank } : {}),
        } as CSSProperties;
        const late = kind === FREE && edge !== null && index >= edge;
        return (
          <Fragment key={index}>
            <span
              className={styles.cell}
              style={style}
              data-kind={kind}
              data-pattern={segment?.pattern}
              data-late={late ? '' : undefined}
              data-dimmed={dim !== null && dim !== kind ? '' : undefined}
              data-busy={isBusy && dim === null ? '' : undefined}
              data-busy-last={isBusy && rank === busyCells - 1 ? '' : undefined}
              aria-hidden="true"
            />
            {thresholdRow !== null && index === (thresholdRow + 1) * columns - 1 ? (
              <span className={styles.threshold} aria-hidden="true">
                <span className={styles.notch} style={{ left: `${String(notch)}%` }} />
              </span>
            ) : null}
          </Fragment>
        );
      })}
    </div>
  );
  const gridBlock = tooltip && !empty ? <Tooltip content={`Each cell is ${cellSize}`}>{grid}</Tooltip> : grid;

  const captionKey = threshold !== null && !keyInLegend;
  const caption =
    !tooltip || captionKey ? (
      <div className={styles.caption}>
        {!tooltip ? (
          <span>
            Each cell is {perCellText} {perCell === 1 ? props.unit.one : props.unit.other}
          </span>
        ) : null}
        {captionKey ? (
          <span className={styles.thresholdLabel}>
            <span className={styles.thresholdKey} aria-hidden="true" />
            {threshold.label}
          </span>
        ) : null}
      </div>
    ) : null;

  const legendKey =
    threshold !== null && keyInLegend ? (
      <p
        className={styles.legendKey}
        data-entrance-last=""
        style={{ '--step': Math.min(entries.length, 7) } as CSSProperties}
      >
        <span className={styles.thresholdKey} aria-hidden="true" />
        {threshold.label}
      </p>
    ) : null;

  const amount = (approx: boolean, value: number): ReactElement => (
    <>
      {approx ? (
        <>
          <span aria-hidden="true">~</span>
          <span className={styles.srOnly}>about </span>
        </>
      ) : null}
      <SwapText text={format(value)} />
    </>
  );
  const toggle = (key: string): void =>
    setOpened((current) => {
      const next = new Set(current);
      if (!next.delete(key)) next.add(key);
      return next;
    });

  const list = (
    <ul className={styles.legend} aria-label={`${props.label} legend`}>
      {entries.map((row, index) => {
        const sub = row.rows.filter((item) => item.value > 0);
        const open = sub.length > 0 && opened.has(row.key);
        const subId = `${baseId}-${row.key}`;
        return (
          <li
            key={row.key}
            className={styles.row}
            tabIndex={sub.length > 0 ? undefined : 0}
            data-free={row.key === FREE ? '' : undefined}
            data-entrance-last={legendKey === null && index === entries.length - 1 ? '' : undefined}
            style={
              {
                '--step': Math.min(index, 7),
                ...(row.color !== undefined ? { '--c': row.color } : {}),
              } as CSSProperties
            }
            onPointerEnter={() => light(row.key)}
            onPointerLeave={() => light(null)}
            onFocus={() => light(row.key)}
            onBlur={() => light(null)}
          >
            <span
              className={styles.key}
              data-kind={row.key === FREE || row.key === RESERVED ? row.key : 'segment'}
              data-pattern={row.pattern}
              aria-hidden="true"
            />
            {sub.length > 0 ? (
              <button
                type="button"
                className={styles.toggle}
                aria-expanded={open}
                aria-controls={subId}
                aria-describedby={`${subId}-value ${subId}-share`}
                onClick={() => toggle(row.key)}
              >
                <ChevronRight className={styles.chevron} size={12} strokeWidth={1.75} aria-hidden="true" />
                <span className={styles.label}>{row.label}</span>
              </button>
            ) : (
              <span className={styles.label}>{row.label}</span>
            )}
            {/* The toggle names only the part; its size and share are read as its description. */}
            <span id={`${subId}-value`} className={styles.value} data-zero={row.value === 0 ? '' : undefined}>
              {amount(row.approx, row.value)}
            </span>
            <span id={`${subId}-share`} className={styles.share}>
              <SwapText text={shareOf(row.value)} />
            </span>
            {sub.length > 0 ? (
              <ul id={subId} className={styles.subRows} aria-label={row.label} hidden={!open}>
                {sub.map((item) => (
                  <li key={item.key} className={styles.subRow}>
                    <span className={styles.subLabel}>{item.label}</span>
                    <span className={styles.value}>{amount(item.approx === true, item.value)}</span>
                  </li>
                ))}
              </ul>
            ) : null}
          </li>
        );
      })}
    </ul>
  );

  const hasNote = props.legendNote !== undefined && props.legendNote !== null && props.legendNote !== false;
  const note = hasNote ? <div className={styles.legendNote}>{props.legendNote}</div> : null;

  return (
    <div
      ref={ref}
      className={cn(styles.root, props.className)}
      data-entrance={entrance}
      data-dim={dim ?? undefined}
      data-legend={beside ? 'beside' : undefined}
      data-free-color={props.freeColor !== undefined ? '' : undefined}
      data-busy-wave={busy.wave ? '' : undefined}
      style={
        {
          '--cols': columns,
          '--rows': rows,
          '--cells': cells,
          ...(busyKey !== null ? { '--busy-cells': Math.max(1, busyCells) } : {}),
          ...(props.freeColor !== undefined ? { '--free-cell': props.freeColor } : {}),
        } as CSSProperties
      }
      onTransitionEnd={busyKey !== null ? onTransitionEnd : undefined}
    >
      {beside ? (
        <div className={styles.body}>
          <div className={styles.gridCol}>
            {gridBlock}
            {caption}
          </div>
          <div className={styles.legendCol}>
            {list}
            {legendKey}
            {note}
          </div>
        </div>
      ) : (
        <>
          {gridBlock}
          {caption}
          {list}
          {legendKey}
          {note}
        </>
      )}
    </div>
  );
}
