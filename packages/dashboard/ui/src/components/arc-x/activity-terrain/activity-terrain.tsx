import { RotateCcw } from 'lucide-react';
import {
  useEffect,
  useEffectEvent,
  useId,
  useRef,
  useState,
  type CSSProperties,
  type FocusEvent,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';

import { Button } from '../../arc/button/button';
import { NumberValue } from '../number-value/number-value';
import { Placeholder } from '../placeholder/placeholder';
import styles from './activity-terrain.module.css';
import { createTerrain, type Terrain } from './terrain-engine';
import {
  indexOf,
  sameCell,
  type TerrainCell,
  type TerrainKind,
  type TerrainLayer,
  type TerrainTick,
} from './terrain-grid';

export type TerrainCamera = 'top' | 'perspective';

/** Every word the terrain itself shows or speaks; the caller owns the copy. */
export interface TerrainWords {
  reset: string;
  retry: string;
  /** The 3D pointer hint after the footnote. */
  pointer: { fine: string; touch: string };
  /** Screen reader hint of the plot, per camera. */
  keys: { top: string; perspective: string };
  /** Live region prefixes and the line for a cleared selection. */
  pinned: string;
  focused: string;
  returned: string;
}

export interface ActivityTerrainProps {
  /** Name of the plot group: "Token activity grid". */
  label: string;
  /** Text alternative of the canvas. */
  summary: string;
  /** 'held' dims the canvas after --duration-hold, as ChartCard does. */
  state: 'ready' | 'held' | 'loading' | 'error';
  error?: { message: string; retry?: () => void };
  cols: number;
  rows: number;
  /** A new array means new data: its layer change ripples out from `marked`. */
  kinds: readonly TerrainKind[];
  layer: TerrainLayer;
  camera: TerrainCamera;
  /** Row labels, long and one letter: [['Mon', 'M'], ...]. */
  rowLabels: readonly (readonly [string, string])[];
  /** Column ticks (months). */
  colTicks: readonly TerrainTick[];
  /** Text of the pill on the column axis for the highlighted cell: "Nov 25", or "Nov 23 to 29" for a column unit. */
  colPill: (cell: TerrainCell) => string;
  /** The cell that gets a thin ring (today). */
  marked: TerrainCell | null;
  /** Where keyboard focus starts (today). */
  start: TerrainCell;
  /** Pinned (Top) or flown-to (3D) cell. Controlled. */
  selected: TerrainCell | null;
  onSelectedChange: (cell: TerrainCell | null) => void;
  /** Content of the floating readout; `TerrainReadout` draws the parts. */
  renderReadout: (cell: TerrainCell) => ReactNode;
  /** One sentence for the live region. */
  describe: (cell: TerrainCell) => string;
  /** The hidden table (memoized by the caller). */
  table: ReactNode;
  legend: { low: string; high: string };
  words: TerrainWords;
  /** Left side of the row under the plot. */
  footnote?: ReactNode;
  /** Right end of the row under the plot, after the legend. */
  trailing?: ReactNode;
}

/** The legend's ramp steps: positions 0, 0.4, 0.6, 0.8 and 1 after the engine's `p ^ 0.9` mix. */
const RAMP_STEPS = [0, 0.44, 0.63, 0.82, 1];
const DEG = Math.PI / 180;

/**
 * A weeks by days terrain on canvas: a flat heatmap from the top, bars in 3D. Draws no card and no header (the caller's
 * Panel is the card). Loading and error take the stage box at the current camera's height, so a state change never
 * moves the page.
 */
export function ActivityTerrain(props: ActivityTerrainProps): ReactElement {
  const hintId = useId();
  const live = props.state === 'ready' || props.state === 'held';
  const top = props.camera === 'top';
  const style = { '--cols': props.cols, '--rows': props.rows } as CSSProperties;

  return (
    <div className={styles.root} style={style} data-held={props.state === 'held' ? '' : undefined}>
      {live ? (
        <Stage {...props} hintId={hintId} />
      ) : (
        <div className={styles.stage}>
          <div className={styles.plot} data-view={top ? 'top' : '3d'}>
            {props.state === 'loading' ? (
              <Placeholder height="100%" radius="control" />
            ) : (
              <div className={styles.message} role="alert">
                <span>{props.error?.message}</span>
                {props.error?.retry !== undefined ? (
                  <Button variant="secondary" size="sm" onClick={props.error.retry}>
                    {props.words.retry}
                  </Button>
                ) : null}
              </div>
            )}
          </div>
        </div>
      )}
      <div className={styles.legend}>
        <p className={styles.note}>
          {props.footnote}
          <span id={hintId}>
            {live && !top ? (
              <span className={styles.hint}>
                {' '}
                <span className={styles.hintFine}>{props.words.pointer.fine}</span>
                <span className={styles.hintTouch}>{props.words.pointer.touch}</span>
              </span>
            ) : null}
            <span className={styles.srOnly}> {top ? props.words.keys.top : props.words.keys.perspective}</span>
          </span>
        </p>
        <span className={styles.end}>
          <span className={styles.scale} aria-hidden="true">
            {props.legend.low}
            <span className={styles.ramp}>
              {RAMP_STEPS.map((k) => (
                <span key={k} style={{ '--k': k } as CSSProperties} />
              ))}
            </span>
            {props.legend.high}
          </span>
          {props.trailing}
        </span>
      </div>
    </div>
  );
}

function Stage(props: ActivityTerrainProps & { hintId: string }): ReactElement {
  const { cols, rows, kinds, layer, selected, marked, colTicks, words } = props;
  const top = props.camera === 'top';
  const [active, setActive] = useState<TerrainCell | null>(null);
  // The panel keeps its last reading while it fades out.
  const [shown, setShown] = useState<TerrainCell | null>(selected);
  const [moved, setMoved] = useState(false);
  const [live, setLive] = useState('');

  const stageRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const engine = useRef<Terrain | null>(null);
  const applied = useRef<{ key: string; kinds: readonly TerrainKind[] } | null>(null);
  const lastSelected = useRef<TerrainCell | null>(null);

  const isValue = (row: number, col: number): boolean =>
    row >= 0 && row < rows && col >= 0 && col < cols && kinds[indexOf({ row, col }, cols)] === 'value';

  function pick(cell: TerrainCell | null): void {
    props.onSelectedChange(cell !== null && sameCell(cell, selected) ? null : cell);
  }
  function point(cell: TerrainCell | null): void {
    setActive(cell);
    if (cell) setShown(cell);
    engine.current?.setActive(cell);
  }

  const onHover = useEffectEvent((cell: TerrainCell | null) => {
    setActive(cell);
    if (cell) setShown(cell);
  });
  const onPick = useEffectEvent((cell: TerrainCell | null) => pick(cell));
  const colPill = useEffectEvent((cell: TerrainCell) => props.colPill(cell));
  const initial = useEffectEvent(() => ({
    kinds: props.kinds,
    layer: props.layer,
    top: props.camera === 'top',
    rowLabels: props.rowLabels,
    colTicks: props.colTicks,
    marked: props.marked,
    selected: props.selected,
  }));
  const origin = useEffectEvent((fromData: boolean) => (fromData ? props.marked : (active ?? props.selected)));
  const announce = useEffectEvent((next: TerrainCell | null, previous: TerrainCell | null) => {
    if (next !== null) setLive(`${props.camera === 'top' ? words.pinned : words.focused} ${props.describe(next)}`);
    else if (previous !== null) setLive(words.returned);
  });

  useEffect(() => {
    const stage = stageRef.current;
    const plot = plotRef.current;
    const canvas = canvasRef.current;
    const panel = panelRef.current;
    if (!stage || !plot || !canvas || !panel) return;
    const start = initial();
    const terrain = createTerrain(
      { root: stage, plot, canvas, panel },
      {
        onHover: (cell) => onHover(cell),
        onPick: (cell) => onPick(cell),
        onMoved: setMoved,
        colPill: (cell) => colPill(cell),
      },
      { cols, rows, ...start },
    );
    if (start.selected !== null) terrain.setFocus(start.selected);
    engine.current = terrain;
    applied.current = { key: start.layer.key, kinds: start.kinds };
    lastSelected.current = start.selected;
    return () => {
      terrain.destroy();
      engine.current = null;
    };
  }, [cols, rows]);

  useEffect(() => {
    const eng = engine.current;
    const prev = applied.current;
    if (eng === null || prev === null || (prev.key === layer.key && prev.kinds === kinds)) return;
    eng.setLayer(layer, kinds, origin(prev.kinds !== kinds));
    applied.current = { key: layer.key, kinds };
  }, [layer, kinds]);

  useEffect(() => {
    engine.current?.setAxis(colTicks, marked);
  }, [colTicks, marked]);

  useEffect(() => {
    engine.current?.setView(top);
  }, [top]);

  useEffect(() => {
    const previous = lastSelected.current;
    if (selected === previous || (selected !== null && sameCell(selected, previous))) return;
    lastSelected.current = selected;
    engine.current?.setFocus(selected);
    if (selected !== null) setShown(selected);
    announce(selected, previous);
  }, [selected]);

  function resetView(): void {
    engine.current?.reset();
    props.onSelectedChange(null);
    setMoved(false);
  }

  /** The cell `d` steps away; past the recorded days it stops at the last one (a move from outside finds the first). */
  function move(base: TerrainCell, dRow: number, dCol: number): TerrainCell {
    const n = Math.max(Math.abs(dRow), Math.abs(dCol));
    const sr = Math.sign(dRow);
    const sc = Math.sign(dCol);
    const fromValue = isValue(base.row, base.col);
    let best: TerrainCell | null = null;
    for (let k = 1; ; k += 1) {
      const row = base.row + sr * k;
      const col = base.col + sc * k;
      if (row < 0 || row >= rows || col < 0 || col >= cols) break;
      if (isValue(row, col)) {
        best = { row, col };
        if (k >= n) break;
      } else if (best !== null || (k >= n && fromValue)) break;
    }
    return best ?? base;
  }
  function edge(base: TerrainCell, last: boolean): TerrainCell {
    for (let k = 0; k < cols; k += 1) {
      const col = last ? cols - 1 - k : k;
      if (isValue(base.row, col)) return { row: base.row, col };
    }
    return base;
  }

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>): void => {
    const eng = engine.current;
    if (!eng) return;
    const arrows: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    if (e.key === 'Escape') {
      if (selected) pick(null);
      else if (active) {
        point(null);
        setLive('');
      } else return;
      e.preventDefault();
      return;
    }
    if (e.key === '+' || e.key === '=' || e.key === '-' || e.key === '_') {
      if (top) return;
      e.preventDefault();
      eng.zoom(e.key === '+' || e.key === '=' ? 1.25 : 0.8);
      return;
    }
    if (e.key === 'Enter' || e.key === ' ') {
      const cell = active ?? selected;
      if (!cell) return;
      e.preventDefault();
      pick(cell);
      return;
    }
    if (e.shiftKey && e.key in arrows) {
      e.preventDefault();
      const [dRow, dCol] = arrows[e.key];
      eng.orbit(-dCol * 15 * DEG, -dRow * 8 * DEG);
      return;
    }
    const pages: Record<string, number> = { PageUp: -4, PageDown: 4 };
    if (!(e.key in arrows) && !(e.key in pages) && e.key !== 'Home' && e.key !== 'End') return;
    e.preventDefault();
    const base = active ?? selected;
    let next: TerrainCell = props.start;
    if (base) {
      if (e.key === 'Home' || e.key === 'End') next = edge(base, e.key === 'End');
      else if (e.key in pages) next = move(base, 0, pages[e.key]);
      else {
        const [dRow, dCol] = arrows[e.key];
        if (dRow !== 0 && layer.unit === 'column') return;
        next = move(base, dRow, dCol);
      }
    }
    point(next);
    setLive(props.describe(next));
  };

  const onFocus = (e: FocusEvent<HTMLDivElement>): void => {
    if (active || selected || !e.currentTarget.matches(':focus-visible')) return;
    point(props.start);
    setLive(props.describe(props.start));
  };

  const display = active ?? selected;
  const resettable = !top && (moved || selected !== null);

  return (
    <div ref={stageRef} className={styles.stage}>
      <div
        ref={plotRef}
        className={styles.plot}
        data-view={top ? 'top' : '3d'}
        tabIndex={0}
        role="group"
        aria-label={props.label}
        aria-describedby={props.hintId}
        onKeyDown={onKeyDown}
        onFocus={onFocus}
        onBlur={() => {
          if (active) point(null);
        }}
      >
        <canvas ref={canvasRef} className={styles.canvas} role="img" aria-label={props.summary} />
      </div>
      <button
        type="button"
        className={styles.reset}
        onClick={resetView}
        data-hidden={resettable ? undefined : ''}
        aria-hidden={resettable ? undefined : true}
        tabIndex={resettable ? undefined : -1}
      >
        <RotateCcw size={14} strokeWidth={1.75} aria-hidden="true" />
        {words.reset}
      </button>
      {createPortal(
        <div ref={panelRef} className={styles.panel} data-show={display ? '' : undefined} aria-hidden="true">
          {shown ? props.renderReadout(shown) : null}
        </div>,
        document.body,
      )}
      <p className={styles.srOnly} aria-live="polite">
        {live}
      </p>
      <div className={styles.srOnly}>{props.table}</div>
    </div>
  );
}

export interface ReadoutPart {
  key: string;
  label: string;
  value: number;
  /** CSS color: 'var(--data-cached)'. */
  color: string;
  text: string;
}

export interface ReadoutRow {
  key: string;
  label: string;
  text: string;
}

export interface TerrainReadoutProps {
  head: string;
  /** Muted, right of the head: the year. */
  aside: string;
  value?: { text: string; unit: string };
  /** A split bar, then one row per part with its color dot. */
  parts?: readonly ReadoutPart[];
  rows?: readonly ReadoutRow[];
  line?: string;
}

/** The parts of a readout: head, value (rolls its digits on change), split bar, rows. */
export function TerrainReadout(props: TerrainReadoutProps): ReactElement {
  const parts = props.parts ?? [];
  const rows = props.rows ?? [];
  const drawn = parts.filter((part) => part.value > 0);
  return (
    <>
      <p className={styles.panelHead}>
        <span>{props.head}</span>
        <span>{props.aside}</span>
      </p>
      {props.value !== undefined ? (
        <p className={styles.panelValue}>
          <NumberValue text={props.value.text} unit={props.value.unit} countUp={false} />
          <span className={styles.panelUnit}>{props.value.unit}</span>
        </p>
      ) : null}
      {props.line !== undefined ? <p className={styles.panelLine}>{props.line}</p> : null}
      {drawn.length > 0 ? (
        <span className={styles.parts}>
          {drawn.map((part) => (
            <span key={part.key} style={{ flexGrow: part.value, '--c': part.color } as CSSProperties} />
          ))}
        </span>
      ) : null}
      {parts.length + rows.length > 0 ? (
        <dl className={styles.panelRows}>
          {parts.map((part) => (
            <div key={part.key}>
              <dt>
                <span className={styles.dot} style={{ '--c': part.color } as CSSProperties} />
                {part.label}
              </dt>
              <dd>{part.text}</dd>
            </div>
          ))}
          {rows.map((row) => (
            <div key={row.key}>
              <dt>{row.label}</dt>
              <dd>{row.text}</dd>
            </div>
          ))}
        </dl>
      ) : null}
    </>
  );
}
