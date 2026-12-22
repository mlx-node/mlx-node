import {
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { motionTokens } from '../../arc/motion-tokens';
import { ChartTooltip, type TooltipRow } from '../chart/chart-tooltip';
import chart from '../chart/chart.module.css';
import { FloatTip, inside } from '../chart/float-tip';
import { percentOf, percentText } from '../chart/percent';
import { PlainFigure } from '../chart/plain-figure';
import { useChartSize } from '../chart/use-chart-size';
import { useSprings, type Vectors } from '../chart/use-springs';
import { useTextSizes } from '../chart/use-text-sizes';
import { useStaticMotion } from '../motion/use-static-motion';
import { NumberValue } from '../number-value/number-value';
import styles from './flow-chart.module.css';
import {
  BAR,
  columnsOf,
  flowColumns,
  flowHeight,
  flowMarks,
  flowSlots,
  isDense,
  LABEL_GAP,
  nodeValues,
  ribbonPath,
  traceFlow,
  type FlowLink,
  type FlowNode,
  type FlowPick,
} from './flow-layout';

export interface FlowChartProps {
  label: string;
  /** Over the plot; an empty string draws no line. */
  unitLine: string;
  /** No two have the same name. */
  nodes: readonly FlowNode[];
  links: readonly FlowLink[];
  /** A value as it stands under its name. */
  formatValue: (value: number) => string;
  /** A value with its unit. */
  readValue: (value: number) => string;
  /** Bars and ribbons open from their middle. */
  enter?: boolean;
}

/** A tip names this many of the links of a name. */
const TIP_ROWS = 4;
const TIP_ACROSS = 14;
const TIP_AWAY = 6;
/** Names of the first column with a hue of their own. */
const HUES = 8;
const { spring } = motionTokens;

/** A bar is [x, top, height], a ribbon [start x, end x, top at its start, top at its end, height]. */
function closed(at: readonly number[]): number[] {
  if (at.length === 3) return [at[0], at[1] + at[2] / 2, 0];
  return [at[0], at[1], at[2] + at[4] / 2, at[3] + at[4] / 2, 0];
}

interface Mark {
  key: string;
  hue: string | undefined;
}

interface Marks {
  nodes: readonly FlowNode[];
  links: readonly FlowLink[];
  bars: readonly Mark[];
  ribbons: readonly Mark[];
}

function marksOf(nodes: readonly FlowNode[], links: readonly FlowLink[]): Marks {
  const first = columnsOf(nodes)[0] ?? [];
  const hues = nodes.map((_, i) => {
    const at = first.indexOf(i);
    return at === -1 || at >= HUES ? undefined : `var(--model-${String(at + 1)})`;
  });
  return {
    nodes,
    links,
    bars: nodes.map((node, i) => ({ key: `n${node.name}`, hue: hues[i] })),
    ribbons: links.map((link) => ({
      key: `l${nodes[link.from].name}\u0000${nodes[link.to].name}`,
      hue: hues[link.from],
    })),
  };
}

const hueStyle = (hue: string | undefined): CSSProperties | undefined =>
  hue === undefined ? undefined : ({ '--hue': hue } as CSSProperties);

/** Where an amount goes: names in columns, ribbons between them as thick as their value. */
export function FlowChart(props: FlowChartProps): ReactElement {
  const { nodes, links, formatValue, readValue } = props;
  const still = useStaticMotion();
  const figure = useRef<HTMLElement | null>(null);
  const scroller = useRef<HTMLDivElement | null>(null);
  const probe = useRef<HTMLDivElement | null>(null);
  const elements = useRef(new Map<string, Element>());
  const width = useChartSize(figure);
  const [entered] = useState(props.enter === true && !still);
  const [scrolled, setScrolled] = useState(0);

  // A mark that left the data stays on the page until its spring closed it.
  const [marks, setMarks] = useState(() => ({ now: marksOf(nodes, links), bars: [] as Mark[], ribbons: [] as Mark[] }));
  let shown = marks;
  if (marks.now.nodes !== nodes || marks.now.links !== links) {
    const now = marksOf(nodes, links);
    const left = (before: readonly Mark[], after: readonly Mark[]): Mark[] =>
      still ? [] : before.filter((mark) => !after.some((other) => other.key === mark.key));
    shown = {
      now,
      bars: left([...marks.now.bars, ...marks.bars], now.bars),
      ribbons: left([...marks.now.ribbons, ...marks.ribbons], now.ribbons),
    };
    setMarks(shown);
  }
  const { bars, ribbons } = shown.now;

  const values = useMemo(() => nodeValues(nodes.length, links), [nodes, links]);
  const dense = isDense(nodes);
  const signature = nodes.map((node, i) => `${node.name}\u0000${formatValue(values[i])}`).join('\u0001');
  const sizes = useTextSizes(probe, signature);
  const layout = useMemo(() => {
    if (sizes === null || sizes.signature !== signature) return null;
    const widths = nodes.map((_, i) => sizes.byKey.get(String(i))?.width ?? 0);
    const heights = nodes.map((_, i) => sizes.byKey.get(String(i))?.height ?? 0);
    const height = flowHeight(nodes, heights);
    const columns = flowColumns(nodes, widths, width);
    const { scale, slots } = flowSlots(nodes, links, heights, height);
    return { height, heights, columns, ...flowMarks(links, slots, scale, values) };
  }, [nodes, links, values, sizes, signature, width]);
  // The size of the plot stays while new texts are measured.
  const [plot, setPlot] = useState({ width, height: 220 });
  if (layout !== null && (layout.height !== plot.height || layout.columns.width !== plot.width)) {
    setPlot({ width: layout.columns.width, height: layout.height });
  }

  const [pick, setPick] = useState<{ kind: FlowPick['kind']; key: string } | null>(null);
  const picked = useMemo<FlowPick | null>(() => {
    if (pick === null) return null;
    const index = (pick.kind === 'node' ? bars : ribbons).findIndex((mark) => mark.key === pick.key);
    return index === -1 ? null : { kind: pick.kind, index };
  }, [pick, bars, ribbons]);
  const lit = useMemo(() => traceFlow(nodes, links, picked), [nodes, links, picked]);
  const hue = picked === null ? null : ((picked.kind === 'node' ? bars : ribbons)[picked.index].hue ?? 'var(--accent)');
  // The trace drains in the color it came in.
  const [glow, setGlow] = useState('var(--accent)');
  if (hue !== null && hue !== glow) setGlow(hue);

  const live = useRef<{ marks: Vectors; glow: Vectors }>({ marks: new Map(), glow: new Map() });
  const paint = (): void => {
    const find = (name: string): Element | undefined => elements.current.get(name);
    for (const [key, at] of live.current.marks) {
      const share = Math.min(1, live.current.glow.get(key)?.[0] ?? 0);
      if (at.length === 3) {
        const [x, top, height] = at;
        const bar = (name: string, tall: number): void => {
          const rect = find(name);
          rect?.setAttribute('x', x.toFixed(2));
          rect?.setAttribute('y', top.toFixed(2));
          rect?.setAttribute('height', Math.max(0, tall).toFixed(2));
        };
        bar(key, height);
        bar(`glow ${key}`, height * share);
        const label = find(`label ${key}`);
        if (label instanceof HTMLElement) {
          label.style.transform = `translate(${(x + BAR + LABEL_GAP).toFixed(2)}px, ${(top + height / 2).toFixed(2)}px) translateY(-50%)`;
        }
        continue;
      }
      const [x0, x1, from, to, height] = at;
      find(key)?.setAttribute('d', height > 0 ? ribbonPath(x0 + BAR, x1, from, to, height) : '');
      const tall = height * share;
      find(`glow ${key}`)?.setAttribute('d', tall > 0.02 ? ribbonPath(x0 + BAR, x1, from, to, tall) : '');
    }
  };

  const target =
    layout === null
      ? null
      : new Map<string, readonly number[]>([
          ...bars.map((mark, i) => {
            const bar = layout.bars[i];
            return [mark.key, [layout.columns.x[nodes[i].column], bar.top, bar.height]] as const;
          }),
          ...ribbons.map((mark, i) => {
            const ribbon = layout.ribbons[i];
            const x0 = layout.columns.x[nodes[links[i].from].column];
            const x1 = layout.columns.x[nodes[links[i].to].column];
            return [mark.key, [x0, x1, ribbon.from, ribbon.to, ribbon.height]] as const;
          }),
        ]);
  useSprings(target, {
    spring: spring.smooth,
    grain: 0.02,
    jump: width,
    born: (_, to, first) => (first && !entered ? null : closed(to)),
    gone: (_, at) => closed(at),
    paint: (now) => {
      live.current.marks = now;
      paint();
    },
    onRest: () => {
      setMarks((now) => (now.bars.length + now.ribbons.length === 0 ? now : { ...now, bars: [], ribbons: [] }));
    },
  });
  useSprings(
    new Map([
      ...bars.map((mark, i) => [mark.key, [lit.nodes[i]]] as const),
      ...ribbons.map((mark, i) => [mark.key, [lit.links[i]]] as const),
    ]),
    {
      spring: spring.smooth,
      grain: 0.001,
      paint: (now) => {
        live.current.glow = now;
        paint();
      },
    },
  );

  const onOver = (event: PointerEvent): void => {
    const mark = event.target instanceof Element ? event.target.closest('[data-mark]') : null;
    const key = mark?.getAttribute('data-mark') ?? null;
    setPick(key === null ? null : { kind: key.startsWith('n') ? 'node' : 'link', key });
  };

  const columns = columnsOf(nodes);
  const middleOf = (i: number): number => (layout === null ? 0 : layout.bars[i].top + layout.bars[i].height / 2);
  const nextOf = (key: string): number | undefined => {
    const now = picked?.kind === 'node' ? picked.index : undefined;
    if (key === 'Home') return columns[0]?.[0];
    if (key === 'End') return columns[columns.length - 1]?.[0];
    const across = key === 'ArrowRight' ? 1 : key === 'ArrowLeft' ? -1 : 0;
    const along = key === 'ArrowDown' ? 1 : key === 'ArrowUp' ? -1 : 0;
    if (across === 0 && along === 0) return undefined;
    if (now === undefined) return columns[0]?.[0];
    const column = columns[nodes[now].column];
    if (along !== 0) return column[Math.min(column.length - 1, Math.max(0, column.indexOf(now) + along))];
    const beside = columns[nodes[now].column + across] ?? [];
    return beside.reduce(
      (best, i) => (Math.abs(middleOf(i) - middleOf(now)) < Math.abs(middleOf(best) - middleOf(now)) ? i : best),
      beside[0] ?? now,
    );
  };
  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.key === 'Escape') {
      if (picked === null) return;
      event.preventDefault();
      setPick(null);
      return;
    }
    const next = nextOf(event.key);
    const view = scroller.current;
    if (next === undefined || layout === null || view === null) return;
    event.preventDefault();
    setPick({ kind: 'node', key: bars[next].key });
    const start = layout.columns.x[nodes[next].column];
    const end = start + BAR + LABEL_GAP + (sizes?.byKey.get(String(next))?.width ?? 0);
    const left = start < view.scrollLeft ? start : end > view.scrollLeft + width ? end - width : null;
    if (left !== null) view.scrollTo({ left, behavior: still ? 'auto' : 'smooth' });
  };

  const all = (columns[0] ?? []).reduce((sum, i) => sum + values[i], 0);
  const ends = (i: number): { word: string; list: { name: string; value: number }[] } => {
    const out = links
      .filter((link) => link.from === i)
      .map((link) => ({ name: nodes[link.to].name, value: link.value }));
    const into = links
      .filter((link) => link.to === i)
      .map((link) => ({ name: nodes[link.from].name, value: link.value }));
    const byValue = (list: { name: string; value: number }[]): { name: string; value: number }[] =>
      list.sort((a, b) => b.value - a.value);
    return out.length > 0
      ? { word: CHAT.genui.flowTo, list: byValue(out) }
      : { word: CHAT.genui.flowFrom, list: byValue(into) };
  };
  const ofAll = (i: number): string => fill(CHAT.genui.ofAll, { share: percentText(percentOf(values[i], all)) });

  let tip: ReactNode = null;
  let heard = '';
  if (picked?.kind === 'node') {
    const i = picked.index;
    const { word, list } = ends(i);
    const rows: TooltipRow[] = list.slice(0, TIP_ROWS).map((one) => ({
      key: one.name,
      label: fill(word, { name: one.name }),
      value: percentText(percentOf(one.value, values[i])),
    }));
    tip = (
      <ChartTooltip
        title={nodes[i].name}
        value={readValue(values[i])}
        sub={ofAll(i)}
        rows={rows}
        note={list.length > TIP_ROWS ? fill(CHAT.genui.more, { count: list.length - TIP_ROWS }) : undefined}
      />
    );
    const from = links.filter((link) => link.to === i).map((link) => nodes[link.from].name);
    heard = [
      nodes[i].name,
      readValue(values[i]),
      ofAll(i),
      from.length > 0
        ? fill(CHAT.genui.flowFrom, { name: from.join(', ') })
        : fill(CHAT.genui.flowTo, { name: list.map((one) => one.name).join(', ') }),
    ].join(', ');
  } else if (picked !== null) {
    const link = links[picked.index];
    const title = fill(CHAT.genui.fromTo, { from: nodes[link.from].name, to: nodes[link.to].name });
    const value = readValue(link.value);
    const sub = fill(CHAT.genui.shareOf, {
      share: percentText(percentOf(link.value, values[link.from])),
      name: nodes[link.from].name,
    });
    tip = <ChartTooltip title={title} value={value} sub={sub} rows={[]} />;
    heard = [title, value, sub].join(', ');
  }
  const placeTip = (tipWidth: number, tipHeight: number): { left: number; top: number } => {
    if (layout === null || picked === null) return { left: 0, top: 0 };
    const stands = (left: number, middle: number, half: number): { left: number; top: number } | null => {
      const over = middle - half - tipHeight;
      const top = over >= 0 ? over : middle + half;
      return top + tipHeight > layout.height ? null : { left: inside(left, tipWidth, width), top };
    };
    if (picked.kind === 'link') {
      const link = links[picked.index];
      const ribbon = layout.ribbons[picked.index];
      const x0 = layout.columns.x[nodes[link.from].column] + BAR;
      const left = (x0 + layout.columns.x[nodes[link.to].column]) / 2 - scrolled - tipWidth / 2;
      const middle = (ribbon.from + ribbon.to + ribbon.height) / 2;
      return (
        stands(left, middle, ribbon.height / 2 + TIP_AWAY) ?? {
          left: inside(left, tipWidth, width),
          top: inside(middle - tipHeight / 2, tipHeight, layout.height),
        }
      );
    }
    const start = layout.columns.x[nodes[picked.index].column] - scrolled;
    const middle = middleOf(picked.index);
    const before = start - TIP_ACROSS - tipWidth;
    const over = stands(
      start + BAR + TIP_ACROSS + tipWidth > width ? before : start + BAR + TIP_ACROSS,
      middle,
      layout.heights[picked.index] / 2 + TIP_AWAY,
    );
    if (over !== null) return over;
    // No room over or under the name: past it on its line, else before its bar.
    const past = start + BAR + LABEL_GAP + (sizes?.byKey.get(String(picked.index))?.width ?? 0) + TIP_ACROSS;
    return {
      left: inside(past + tipWidth > width && before >= 0 ? before : past, tipWidth, width),
      top: inside(middle - tipHeight / 2, tipHeight, layout.height),
    };
  };

  const at = (name: string) => (node: Element | null) => {
    if (node === null) elements.current.delete(name);
    else elements.current.set(name, node);
  };
  const labelOf = (i: number, value: ReactNode): ReactNode => (
    <>
      <span className={styles.name}>{nodes[i].name}</span>
      <span className={styles.value}>{value}</span>
    </>
  );

  return (
    <PlainFigure
      figureRef={figure}
      label={props.label}
      unitLine={props.unitLine}
      table={{
        head: [CHAT.genui.from, CHAT.genui.to, CHAT.genui.value],
        rows: links.map((link, i) => ({
          key: ribbons[i].key,
          cells: [nodes[link.from].name, nodes[link.to].name, readValue(link.value)],
        })),
      }}
    >
      <div
        className={styles.box}
        style={{ '--glow': glow } as CSSProperties}
        data-picked={picked === null ? undefined : ''}
        role="group"
        tabIndex={0}
        aria-roledescription={CHAT.genui.flowDiagram}
        aria-label={props.label}
        onPointerOver={onOver}
        onPointerLeave={() => setPick(null)}
        onKeyDown={onKeyDown}
        onBlur={() => setPick(null)}
      >
        <div ref={scroller} className={styles.scroll} onScroll={(event) => setScrolled(event.currentTarget.scrollLeft)}>
          <div className={styles.plot} style={{ width: plot.width, height: plot.height }}>
            <svg className={styles.svg} width={plot.width} height={plot.height} aria-hidden="true" focusable="false">
              {[...shown.ribbons, ...ribbons].map((mark) => (
                <path
                  key={mark.key}
                  ref={at(mark.key)}
                  className={styles.ribbon}
                  data-mark={mark.key}
                  data-hue={mark.hue === undefined ? undefined : ''}
                  style={hueStyle(mark.hue)}
                />
              ))}
              {ribbons.map((mark) => (
                <path key={mark.key} ref={at(`glow ${mark.key}`)} className={styles.ribbonGlow} />
              ))}
              {[...shown.bars, ...bars].map((mark) => (
                <rect
                  key={mark.key}
                  ref={at(mark.key)}
                  className={styles.bar}
                  data-mark={mark.key}
                  data-hue={mark.hue === undefined ? undefined : ''}
                  style={hueStyle(mark.hue)}
                  width={BAR}
                  rx={2.5}
                />
              ))}
              {bars.map((mark) => (
                <rect key={mark.key} ref={at(`glow ${mark.key}`)} className={styles.barGlow} width={BAR} rx={2.5} />
              ))}
            </svg>
            <div className={styles.labels} data-dense={dense ? '' : undefined} aria-hidden="true">
              {bars.map((mark, i) => (
                <div
                  key={mark.key}
                  ref={at(`label ${mark.key}`)}
                  className={styles.label}
                  data-mark={mark.key}
                  data-lit={lit.nodes[i] > 0 ? '' : undefined}
                >
                  {labelOf(i, <NumberValue text={formatValue(values[i])} countUp={false} />)}
                </div>
              ))}
            </div>
            <div ref={probe} className={styles.probe} data-dense={dense ? '' : undefined} aria-hidden="true">
              {nodes.map((node, i) => (
                <div key={node.name} className={styles.label} data-size={String(i)}>
                  {labelOf(i, formatValue(values[i]))}
                </div>
              ))}
            </div>
          </div>
        </div>
        {tip !== null ? <FloatTip place={placeTip}>{tip}</FloatTip> : null}
      </div>
      <p className={chart.srOnly} aria-live="polite" aria-atomic="true">
        {heard}
      </p>
    </PlainFigure>
  );
}
