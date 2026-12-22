import type { UiNode, UiValue } from '@mlx-node/genui/types';
import { useContext, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { NO_VALUE } from '../../../lib/format';
import { ChartCard } from '../chart-card/chart-card';
import { useChartSize } from '../chart/use-chart-size';
import { compactTick, isMoney } from '../chart/value-format';
import { FlowChart } from '../flow-chart/flow-chart';
import type { FlowLink, FlowNode } from '../flow-chart/flow-layout';
import { FunnelChart } from '../funnel-chart/funnel-chart';
import { MiniSpark } from '../mini-spark/mini-spark';
import { InPanel } from '../panel/panel';
import { RadarChart } from '../radar-chart/radar-chart';
import { RingDial, type RingGoal } from '../ring-dial/ring-dial';
import { ShareBar } from '../share-bar/share-bar';
import styles from './gen-ui.module.css';
import {
  CardTitle,
  kidsOf,
  numberProp,
  numberStyle,
  numberText,
  shown,
  stringProp,
  toneOf,
  useUiScope,
  withUnitOnce,
} from './scope';

const MAX_PROFILES = 3;
const MAX_RINGS = 4;
/** From this width the trend of a stat stands beside its value. */
const TREND_BESIDE = 200;

type Fields = { readonly [name: string]: UiValue | undefined };

/** The fields of an item of a list; none for anything that is not an object. */
function fieldsOf(value: UiValue | undefined): Fields {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? value : {};
}

function listOf(value: UiValue | undefined): readonly UiValue[] {
  return Array.isArray(value) ? value : [];
}

function finite(value: UiValue | undefined): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** True for a part that came while the answer streams: only it has a first draw. */
function useEnters(node: UiNode): boolean {
  const scope = useUiScope();
  const [enters] = useState(() => scope.delays.has(node.id));
  return enters;
}

/** How the values of one part read: in a label, in a tip with the unit, and the unit line over the part. */
export interface Reads {
  label: (value: number) => string;
  full: (value: number) => string;
  unitLine: string;
}

export function readsOf(values: readonly (number | null)[], unit: string | undefined): Reads {
  const style = { ...numberStyle(values, unit), years: false };
  const inLabel = unit !== undefined && (isMoney(unit) || unit.startsWith('%') || unit.startsWith('°'));
  const full = (value: number): string => withUnitOnce(numberText(value, style), unit);
  return {
    label: inLabel ? full : (value) => numberText(value, style),
    full,
    unitLine: unit === undefined || inLabel ? '' : unit,
  };
}

interface Profile {
  key: string;
  label: string;
  values: (number | null)[];
}

/** The labels of a chart and the series over them, each with one value for each label. */
function dataOf(node: UiNode): { labels: string[]; series: Profile[] } {
  const labels = listOf(node.props.labels).map((label) => shown(label));
  const series = listOf(node.props.series).map((item, index) => {
    const { name, values } = fieldsOf(item);
    const list = listOf(values);
    return { key: `s${String(index)}`, label: shown(name), values: labels.map((_, at) => finite(list[at])) };
  });
  return { labels, series };
}

/** The card of a chart with its own shape. The title is not said twice, and the chart has a name in any case. */
function PlotCard(props: { title: string; fallback: string; children: (label: string) => ReactNode }): ReactElement {
  const inPanel = useContext(InPanel);
  const card = useContext(CardTitle);
  const label = props.title || card || props.fallback;
  return (
    <ChartCard
      title={props.title.toLowerCase() === card?.toLowerCase() ? '' : props.title}
      label={label}
      subtitle=""
      state="ready"
      height="own"
      flat={inPanel}
      wrap
    >
      {props.children(label)}
    </ChartCard>
  );
}

export function UiShare({ node }: { node: UiNode }): ReactElement | null {
  const { labels, series } = useMemo(() => dataOf(node), [node]);
  const values = series[0]?.values;
  const parts = useMemo(
    () => labels.map((label, i) => ({ key: String(i), label, value: values?.[i] ?? null })),
    [labels, values],
  );
  if (parts.length === 0) return null;
  const reads = readsOf(values ?? [], stringProp(node, 'unit'));
  return (
    <PlotCard title={stringProp(node, 'title') ?? series[0]?.label ?? ''} fallback={CHAT.genui.chart}>
      {(label) => (
        <ShareBar
          label={label}
          unitLine={reads.unitLine}
          parts={parts}
          formatValue={reads.label}
          readValue={reads.full}
        />
      )}
    </PlotCard>
  );
}

export function UiRadar({ node }: { node: UiNode }): ReactElement | null {
  const enters = useEnters(node);
  const { labels, series } = useMemo(() => dataOf(node), [node]);
  const profiles = useMemo(
    () =>
      series
        .slice(0, MAX_PROFILES)
        .map((one, i) => (one.label === '' ? { ...one, label: `Series ${String(i + 1)}` } : one)),
    [series],
  );
  if (labels.length < 3 || profiles.length === 0) return null;
  const unit = stringProp(node, 'unit');
  const reads = readsOf(
    profiles.flatMap((profile) => profile.values),
    unit,
  );
  const top = numberProp(node, 'max') ?? 0;
  const max = top > 0 ? top : Math.max(1, ...profiles.flatMap((profile) => profile.values.map((value) => value ?? 0)));
  return (
    <PlotCard
      title={stringProp(node, 'title') ?? (series.length === 1 ? (series[0]?.label ?? '') : '')}
      fallback={profiles.map((profile) => profile.label).join(', ')}
    >
      {(label) => (
        <RadarChart
          label={label}
          unitLine={fill(CHAT.genui.scale, { max: reads.full(max) })}
          axes={labels}
          profiles={profiles}
          max={max}
          readValue={reads.full}
          enter={enters}
        />
      )}
    </PlotCard>
  );
}

export function UiFunnel({ node }: { node: UiNode }): ReactElement | null {
  const enters = useEnters(node);
  const { labels, series } = useMemo(() => dataOf(node), [node]);
  const values = series[0]?.values;
  const stages = useMemo(
    () => labels.map((label, i) => ({ key: String(i), label, value: Math.max(0, values?.[i] ?? 0) })),
    [labels, values],
  );
  if (stages.length === 0) return null;
  const unit = stringProp(node, 'unit');
  const reads = readsOf(values ?? [], unit);
  return (
    <PlotCard title={stringProp(node, 'title') ?? series[0]?.label ?? ''} fallback={CHAT.genui.chart}>
      {(label) => (
        <FunnelChart
          label={label}
          unitLine={reads.unitLine}
          stages={stages}
          formatValue={reads.label}
          formatShort={(value) =>
            value < 10_000
              ? reads.label(value)
              : withUnitOnce(compactTick(value), reads.unitLine === '' ? unit : undefined)
          }
          readValue={reads.full}
          enter={enters}
        />
      )}
    </PlotCard>
  );
}

function flowOf(node: UiNode): { nodes: FlowNode[]; links: FlowLink[] } {
  const used = new Set<string>();
  const nodes = listOf(node.props.nodes).map((item): FlowNode => {
    const { name, column } = fieldsOf(item);
    const text = shown(name);
    let one = text;
    for (let copy = 2; used.has(one); copy += 1) one = `${text} (${String(copy)})`;
    used.add(one);
    return { name: one, column: Math.max(0, Math.trunc(finite(column) ?? 0)) };
  });
  const links = listOf(node.props.links).flatMap((item): FlowLink[] => {
    const fields = fieldsOf(item);
    const [from, to, value] = [finite(fields.from), finite(fields.to), finite(fields.value)];
    if (from === null || to === null || value === null || value <= 0) return [];
    // A link that does not go forward would send the layout around in a circle.
    if (nodes[from] === undefined || nodes[to] === undefined || nodes[from].column >= nodes[to].column) return [];
    return [{ from, to, value }];
  });
  return { nodes, links };
}

export function UiFlow({ node }: { node: UiNode }): ReactElement | null {
  const enters = useEnters(node);
  const { nodes, links } = useMemo(() => flowOf(node), [node]);
  if (links.length === 0) return null;
  const reads = readsOf(
    links.map((link) => link.value),
    stringProp(node, 'unit'),
  );
  return (
    <PlotCard title={stringProp(node, 'title') ?? ''} fallback={CHAT.genui.flow}>
      {(label) => (
        <FlowChart
          label={label}
          unitLine={reads.unitLine}
          nodes={nodes}
          links={links}
          formatValue={reads.label}
          readValue={reads.full}
          enter={enters}
        />
      )}
    </PlotCard>
  );
}

export function UiRings({ node }: { node: UiNode }): ReactElement | null {
  const scope = useUiScope();
  const enters = useEnters(node);
  const inPanel = useContext(InPanel);
  const card = useContext(CardTitle);
  const rings = kidsOf(scope.fence.nodes, node, 'Ring')
    .slice(0, MAX_RINGS)
    .map((ring): RingGoal => {
      const value = numberProp(ring, 'value') ?? null;
      const max = numberProp(ring, 'max') ?? 100;
      const reads = readsOf([value, max], stringProp(ring, 'unit'));
      return {
        key: ring.id,
        label: stringProp(ring, 'label') ?? '',
        value,
        max,
        valueText: value === null ? NO_VALUE : reads.label(value),
        maxText: reads.full(max),
      };
    });
  if (rings.length === 0) return null;
  const title = stringProp(node, 'title');
  return (
    <RingDial
      label={title ?? CHAT.genui.rings}
      title={title?.toLowerCase() === card?.toLowerCase() ? undefined : title}
      onPage={!inPanel}
      rings={rings}
      enter={enters}
    />
  );
}

/** The small line of a `Stat`: at the end of its value's line, or on a line of its own when the stat is narrow. */
export function StatTrend({ node }: { node: UiNode }): ReactElement | null {
  const values = useMemo(
    () => listOf(node.props.trend).flatMap((value) => (finite(value) === null ? [] : [value as number])),
    [node.props.trend],
  );
  return values.length < 2 ? null : <TrendLine node={node} values={values} />;
}

function TrendLine({ node, values }: { node: UiNode; values: readonly number[] }): ReactElement {
  const enters = useEnters(node);
  const stat = useRef<HTMLElement | null>(null);
  const width = useChartSize(stat, TREND_BESIDE);
  const beside = width >= TREND_BESIDE;
  const reads = readsOf(values, stringProp(node, 'unit'));
  return (
    <span
      ref={(own) => {
        stat.current = own?.parentElement ?? null;
      }}
      className={styles.statTrend}
      data-beside={beside ? '' : undefined}
    >
      <MiniSpark
        data={values}
        label={fill(CHAT.genui.trend, {
          count: values.length,
          first: reads.label(values[0]),
          last: reads.label(values[values.length - 1]),
        })}
        endColor={toneOf(node.props.tone) === 'neutral' ? 'var(--accent)' : 'var(--ui-hue)'}
        width={beside ? undefined : width}
        base={false}
        trace={enters}
      />
    </span>
  );
}
