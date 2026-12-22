import type { UiNode, UiValue } from '@mlx-node/genui/types';
import { Check, CircleAlert, CircleCheck, Info, TriangleAlert } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import {
  createContext,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
} from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { cn } from '../../../lib/cn';
import { holdPlace } from '../../../lib/stick-to-bottom';
import { Badge } from '../../arc/badge/badge';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { Progress } from '../../arc/progress/progress';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../../arc/tabs/tabs';
import { ChartCard } from '../chart-card/chart-card';
import type { ChartPoint, ChartSeries } from '../chart/types';
import { compactTick, headWithUnit } from '../chart/value-format';
import { CheckMark, CheckSteps, type CheckStep } from '../check-steps/check-steps';
import { CodePanel } from '../code-panel/code-panel';
import { DataTable, type DataColumn } from '../data-table/data-table';
import { KeyValue, type KeyValueItem } from '../key-value/key-value';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { NoticeLine } from '../notice-line/notice-line';
import { parseNumeric } from '../number-value/parse-numeric';
import { OptionList } from '../option-list/option-list';
import { InPanel, Panel } from '../panel/panel';
import { StackedBarChart } from '../stacked-bar-chart/stacked-bar-chart';
import { useOwnHeight } from '../stage-swap/use-own-height';
import { StatReading } from '../stat-tile/stat-tile';
import { TrendChart } from '../trend-chart/trend-chart';
import { StatTrend, UiFlow, UiFunnel, UiRadar, UiRings, UiShare } from './charts';
import { UiCodeSteps, UiDetails, UiRating, UiTimeline } from './content';
import { dayOf, firstTab } from './first-tab';
import styles from './gen-ui.module.css';
import { UiInput, UiNumberField, UiSegmented, UiSelect, UiSlider, UiToggle } from './inputs';
import { UiCheck, UiDateField, UiTimeField } from './pickers';
import { UiRoute } from './route';
import {
  CardTitle,
  flag,
  kidsOf,
  numberProp,
  numberStyle,
  numberText,
  sendEvent,
  shown,
  statReading,
  stringProp,
  toneOf,
  useChoice,
  useUiScope,
  words,
} from './scope';
import { UiCover, UiForecast, UiMapLink, UiTicket } from './travel';

/** Deeper parts are not drawn: a tree that points back into itself ends here. */
const MAX_DEPTH = 64;
const MAX_SERIES = 8;
/** Parts that take the whole width of a stack; the others keep their own width and follow its `align`. */
const FILLS: ReadonlySet<string> = new Set([
  'Card',
  'Stack',
  'Columns',
  'Tabs',
  'Table',
  'Chart',
  'Steps',
  'Callout',
  'Progress',
  'KeyValue',
  'Choice',
  'Slider',
  'Input',
  'Select',
  'Flow',
  'Rings',
  'Timeline',
  'Details',
  'DateField',
  'TimeField',
  'CodeSteps',
  'Route',
  'Cover',
  'Ticket',
  'Forecast',
]);

/** The parts of these ids, in order. */
export function UiKids({ ids, depth }: { ids: readonly string[] | undefined; depth: number }): ReactNode {
  if (ids === undefined || ids.length === 0 || depth >= MAX_DEPTH) return null;
  return ids.map((id) => <UiPart key={id} id={id} depth={depth} />);
}

function UiPart({ id, depth }: { id: string; depth: number }): ReactNode {
  const scope = useUiScope();
  const node = scope.fence.nodes.get(id);
  if (node === undefined || node.hidden === true) return null;
  const body = partOf(node, depth + 1);
  // A `Group`, and a tag this page does not know, is only its kids.
  if (body === undefined) return <UiKids ids={node.kids} depth={depth + 1} />;
  return (
    <Arrive id={id} tag={node.tag}>
      {body}
    </Arrive>
  );
}

function partOf(node: UiNode, depth: number): ReactNode | undefined {
  switch (node.tag) {
    case 'Card':
      return <UiCard node={node} depth={depth} />;
    case 'Stack':
      return <UiStack node={node} depth={depth} />;
    case 'Columns':
      return <UiColumns node={node} depth={depth} />;
    case 'Tabs':
      return <UiTabs node={node} depth={depth} />;
    case 'Heading':
      return <h3 className={styles.heading}>{words(node)}</h3>;
    case 'Text':
      return <UiText node={node} />;
    case 'Stat':
      return <UiStat node={node} />;
    case 'KeyValue':
      return <UiKeyValue node={node} />;
    case 'Table':
      return <UiTable node={node} />;
    case 'Chart':
      switch (node.props.kind) {
        case 'share':
          return <UiShare node={node} />;
        case 'radar':
          return <UiRadar node={node} />;
        case 'funnel':
          return <UiFunnel node={node} />;
        default:
          return <UiChart node={node} />;
      }
    case 'Flow':
      return <UiFlow node={node} />;
    case 'Rings':
      return <UiRings node={node} />;
    case 'Timeline':
      return <UiTimeline node={node} parts={(ids) => <UiKids ids={ids} depth={depth} />} />;
    case 'Route':
      return <UiRoute node={node} parts={(ids) => <UiKids ids={ids} depth={depth} />} />;
    case 'Cover':
      return (
        <UiCover node={node}>
          <UiKids ids={node.kids} depth={depth} />
        </UiCover>
      );
    case 'MapLink':
      return <UiMapLink node={node} />;
    case 'Ticket':
      return (
        <UiTicket node={node}>
          <BrokenKids node={node} depth={depth} />
        </UiTicket>
      );
    case 'Forecast':
      return (
        <UiForecast node={node}>
          <BrokenKids node={node} depth={depth} />
        </UiForecast>
      );
    case 'Details':
      return (
        <UiDetails node={node}>
          <UiKids ids={node.kids} depth={depth} />
        </UiDetails>
      );
    case 'Rating':
      return <UiRating node={node} />;
    case 'CodeSteps':
      return (
        <UiCodeSteps node={node}>
          <BrokenKids node={node} depth={depth} />
        </UiCodeSteps>
      );
    case 'Steps':
      return <UiSteps node={node} />;
    case 'Diff':
      return <UiDiff node={node} />;
    case 'Callout':
      return <UiCallout node={node} />;
    case 'Badge':
      return (
        <Badge tone={toneOf(node.props.tone)} className={styles.badge}>
          {words(node)}
        </Badge>
      );
    case 'Progress':
      return (
        <Progress
          value={numberProp(node, 'value') ?? 0}
          max={numberProp(node, 'max') ?? 100}
          label={stringProp(node, 'label')}
          showValue
        />
      );
    case 'Choice':
      return <UiChoice node={node} />;
    case 'Button':
      return <UiButton node={node} />;
    case 'Slider':
      return <UiSlider node={node} />;
    case 'Toggle':
      return <UiToggle node={node} />;
    case 'Select':
      return <UiSelect node={node} />;
    case 'Segmented':
      return <UiSegmented node={node} />;
    case 'Input':
      return <UiInput node={node} />;
    case 'NumberField':
      return <UiNumberField node={node} />;
    case 'Check':
      return <UiCheck node={node} />;
    case 'DateField':
      return <UiDateField node={node} />;
    case 'TimeField':
      return <UiTimeField node={node} />;
    case 'Broken':
      return <UiBroken />;
    default:
      return undefined;
  }
}

/** A part that came while the answer streams fades in, rises and comes into focus; one already there stays still. */
function Arrive({ id, tag, children }: { id: string; tag?: string; children: ReactNode }): ReactElement {
  const scope = useUiScope();
  const still = useStaticMotion();
  const delay = scope.delays.get(id);
  const from = still
    ? { opacity: 0 }
    : { opacity: 0, y: motionX.reveal.rise, filter: `blur(${motionTokens.blur.soft}px)` };
  return (
    <motion.div
      className={styles.part}
      data-tag={tag}
      data-fill={tag !== undefined && FILLS.has(tag) ? '' : undefined}
      initial={delay === undefined ? false : from}
      animate={{ opacity: 1, y: 0, filter: 'blur(0px)', transitionEnd: { filter: 'none' } }}
      transition={still ? { duration: motionTokens.duration.instant } : { ...motionTokens.spring.smooth, delay }}
    >
      {children}
    </motion.div>
  );
}

function UiCard({ node, depth }: { node: UiNode; depth: number }): ReactElement {
  const inPanel = useContext(InPanel);
  const title = stringProp(node, 'title');
  const subtitle = stringProp(node, 'subtitle');
  if (inPanel) {
    return (
      <section className={styles.flatCard} aria-label={title}>
        {title !== undefined || subtitle !== undefined ? (
          <div className={styles.cardHead}>
            {title !== undefined ? <h4 className={styles.cardTitle}>{title}</h4> : null}
            {subtitle !== undefined ? <p className={styles.cardSub}>{subtitle}</p> : null}
          </div>
        ) : null}
        <div className={styles.column}>
          <CardTitle.Provider value={title}>
            <UiKids ids={node.kids} depth={depth} />
          </CardTitle.Provider>
        </div>
      </section>
    );
  }
  return (
    <Panel
      title={title}
      description={title === undefined ? undefined : subtitle}
      headingLevel={3}
      wrap
      ariaLabel={title === undefined ? (subtitle ?? CHAT.genui.label) : undefined}
    >
      <div className={styles.column}>
        {title === undefined && subtitle !== undefined ? <p className={styles.cardSub}>{subtitle}</p> : null}
        <CardTitle.Provider value={title}>
          <UiKids ids={node.kids} depth={depth} />
        </CardTitle.Provider>
      </div>
    </Panel>
  );
}

/** A row of only numbers: it stays a row on a narrow answer, with narrower columns. */
function useOnlyStats(node: UiNode): boolean {
  const kids = kidsOf(useUiScope().fence.nodes, node);
  return kids.length > 1 && kids.every((kid) => kid.tag === 'Stat');
}

function UiColumns({ node, depth }: { node: UiNode; depth: number }): ReactElement {
  const stats = useOnlyStats(node);
  return (
    <div className={stats ? styles.stats : styles.columns}>
      <UiKids ids={node.kids} depth={depth} />
    </div>
  );
}

function UiStack({ node, depth }: { node: UiNode; depth: number }): ReactElement {
  const gap = node.props.gap === 's' || node.props.gap === 'l' ? node.props.gap : 'm';
  const align = node.props.align === 'center' || node.props.align === 'end' ? node.props.align : 'start';
  const stats = useOnlyStats(node);
  if (stats && node.props.direction === 'row') {
    return (
      <div className={styles.stats}>
        <UiKids ids={node.kids} depth={depth} />
      </div>
    );
  }
  return (
    <div
      className={styles.stack}
      data-direction={node.props.direction === 'row' ? 'row' : 'column'}
      data-gap={gap}
      data-align={align}
    >
      <UiKids ids={node.kids} depth={depth} />
    </div>
  );
}

function UiText({ node }: { node: UiNode }): ReactElement {
  const scope = useUiScope();
  return (
    <div className={styles.text} data-muted={flag(node, 'muted') ? '' : undefined}>
      {scope.markdown(words(node))}
    </div>
  );
}

/** ↗ for a rise, ↘ for a fall, as the stat tiles draw a delta. */
function deltaGlyph(delta: UiValue | undefined): string | null {
  if (typeof delta === 'number') return delta > 0 ? '↗' : delta < 0 ? '↘' : null;
  if (typeof delta !== 'string' || delta === '') return null;
  const first = delta[0];
  return first === '+' ? '↗' : first === '-' || first === '\u2212' ? '↘' : null;
}

function UiStat({ node }: { node: UiNode }): ReactElement {
  const { text: value, unit } = statReading(node.props.value, stringProp(node, 'unit'));
  const delta = shown(node.props.delta);
  const glyph = deltaGlyph(node.props.delta);
  const tone = toneOf(node.props.tone);
  return (
    <div className={cn(styles.stat, styles.tone)} data-tone={tone}>
      <span className={styles.statLabel}>{stringProp(node, 'label') ?? ''}</span>
      <span className={cn(styles.statValue, delta === '' && tone !== 'neutral' && styles.statTone)}>
        {value !== '' && parseNumeric(value) !== null ? (
          <StatReading value={value} unit={unit} />
        ) : (
          <span className={styles.statReading}>
            <span className={styles.statText}>{value}</span>
            {unit !== undefined ? <span className={styles.statUnit}>{unit}</span> : null}
          </span>
        )}
      </span>
      {delta !== '' ? (
        <span className={styles.delta}>
          {glyph !== null ? <span aria-hidden="true">{glyph}</span> : null}
          {delta}
        </span>
      ) : null}
      <StatTrend node={node} />
    </div>
  );
}

function UiKeyValue({ node }: { node: UiNode }): ReactElement {
  const scope = useUiScope();
  const items: KeyValueItem[] = kidsOf(scope.fence.nodes, node, 'Item').map((item) => {
    const value = words(item, 'value');
    return { key: item.id, label: stringProp(item, 'label') ?? '', value: value === '' ? null : <span>{value}</span> };
  });
  return <KeyValue items={items} layout="rows" wrap />;
}

interface TableColumn {
  label: string;
  unit: string | null;
  align: 'start' | 'end';
}

function columnsOf(node: UiNode): TableColumn[] {
  const list = node.props.columns;
  if (!Array.isArray(list)) return [];
  return list.map((column) => {
    if (column === null || typeof column !== 'object' || Array.isArray(column)) {
      return { label: shown(column), unit: null, align: 'start' };
    }
    const unit = typeof column.unit === 'string' && column.unit !== '' ? column.unit : null;
    return { label: shown(column.label), unit, align: column.align === 'end' ? 'end' : 'start' };
  });
}

function cellOf(row: UiNode, index: number): UiValue {
  const cells = row.props.cells;
  return Array.isArray(cells) ? (cells[index] ?? null) : null;
}

const rowKey = (row: UiNode): string => row.id;

/** "$1,200" and "4%" sort by their number. */
function sortKey(value: UiValue): number | string | null {
  if (typeof value !== 'string') return typeof value === 'number' ? value : null;
  const parsed = parseNumeric(value.trim());
  if (parsed === null || (parsed.suffix !== '' && parsed.suffix !== '%')) return value;
  return parsed.prefix.includes('-') || parsed.prefix.includes('\u2212') ? -parsed.value : parsed.value;
}

function UiTable({ node }: { node: UiNode }): ReactElement {
  const scope = useUiScope();
  const nodes = scope.fence.nodes;
  const columns = useMemo(() => columnsOf(node), [node]);
  const sorts = node.props.sort !== false;
  const rows = useMemo(() => kidsOf(nodes, node, 'Row'), [nodes, node]);
  // A table already there at the first look stands still with its rows; one that arrives brings its rows in.
  const [entered] = useState(() => scope.delays.has(node.id));
  const table = useMemo(
    (): DataColumn<UiNode>[] =>
      columns.map((column, index) => {
        const style = numberStyle(
          rows.map((row) => cellOf(row, index)),
          column.unit ?? undefined,
        );
        return {
          id: String(index),
          header: headWithUnit(column.label, column.unit ?? ''),
          align: column.align,
          cell: (row) => {
            const value = cellOf(row, index);
            return (
              <span className={cn(styles.cellText, styles.tone)} data-tone={toneOf(row.props.tone)}>
                {typeof value === 'number' ? numberText(value, style) : shown(value)}
              </span>
            );
          },
          sortValue: sorts ? (row) => sortKey(cellOf(row, index)) : undefined,
        };
      }),
    [columns, rows, sorts],
  );
  return (
    <DataTable
      caption={columns.map((column) => column.label).join(', ')}
      columns={table}
      rows={rows}
      rowKey={rowKey}
      layout="content"
      revealNew
      stillFirst={!entered}
    />
  );
}

function UiChart({ node }: { node: UiNode }): ReactElement {
  const inPanel = useContext(InPanel);
  const kind = node.props.kind === 'line' || node.props.kind === 'area' ? node.props.kind : 'bar';
  const unit = stringProp(node, 'unit') ?? '';
  const { labels, series: list } = node.props;
  const card = useContext(CardTitle);
  const { data, series, values, only } = useMemo(() => {
    const names = Array.isArray(labels) ? labels.map((label) => shown(label)) : [];
    const given = Array.isArray(list) ? list.slice(0, MAX_SERIES) : [];
    const series: ChartSeries[] = given.map((item, index) => {
      const name = item !== null && typeof item === 'object' && !Array.isArray(item) ? shown(item.name) : '';
      return {
        key: `s${index}`,
        label: name === '' ? `Series ${index + 1}` : name,
        color: `var(--model-${index + 1})`,
      };
    });
    const data: ChartPoint[] = names.map((label, at) => {
      const values: Record<string, number | null> = {};
      given.forEach((item, index) => {
        const row = item !== null && typeof item === 'object' && !Array.isArray(item) ? item.values : undefined;
        const value = Array.isArray(row) ? row[at] : undefined;
        values[`s${index}`] = typeof value === 'number' ? value : null;
      });
      return { key: String(at), label, axisLabel: label, values };
    });
    const values = data.flatMap((point) => Object.values(point.values)).filter((value) => value !== null);
    const [first] = given;
    const only =
      given.length === 1 && first !== null && typeof first === 'object' && !Array.isArray(first)
        ? shown(first?.name)
        : '';
    return { data, series, values, only };
  }, [labels, list]);
  // The legend names two or more series; one series with no title is named by its name.
  const title = stringProp(node, 'title') ?? only;
  const label = title || card || series.map((item) => item.label).join(', ') || CHAT.genui.chart;
  const style = { ...numberStyle(values, unit), years: false };
  const format = (value: number): string => numberText(value, style);
  const tick = (value: number): string => (Math.abs(value) < 10_000 ? shown(value) : compactTick(value));
  const low = Math.min(...values);
  const high = Math.max(...values);
  return (
    <ChartCard
      title={title.toLowerCase() === card?.toLowerCase() ? '' : title}
      label={label}
      subtitle=""
      state="ready"
      flat={inPanel}
      wrap
    >
      {kind === 'bar' ? (
        <StackedBarChart
          label={label}
          unit={unit}
          data={data}
          series={series}
          mode={flag(node, 'stacked') && low >= 0 ? 'stacked' : 'grouped'}
          formatValue={format}
          formatTick={tick}
        />
      ) : (
        <TrendChart
          label={label}
          unit={unit}
          data={data}
          series={series}
          fill={kind === 'area' ? 'all' : 'none'}
          // Prices from 180 to 195 are a flat line on an axis that starts at 0.
          yMin={low < 0 || (kind === 'line' && low > high / 2) ? 'auto' : 0}
          formatValue={format}
          formatTick={tick}
        />
      )}
    </ChartCard>
  );
}

function UiSteps({ node }: { node: UiNode }): ReactElement {
  const scope = useUiScope();
  const steps: CheckStep[] = kidsOf(scope.fence.nodes, node, 'Step').map((step) => {
    const status = step.props.status;
    return {
      id: step.id,
      title: stringProp(step, 'title') ?? '',
      sub:
        step.text === undefined || step.text === '' ? undefined : (
          <span className={styles.detail}>{scope.markdown(step.text)}</span>
        ),
      state: status === 'done' ? 'done' : status === 'current' ? 'current' : 'todo',
    };
  });
  return <CheckSteps className={styles.steps} label={CHAT.genui.steps} steps={steps} doneLabel={CHAT.genui.stepDone} />;
}

function UiDiff({ node }: { node: UiNode }): ReactElement {
  const segments = Array.isArray(node.props.segments) ? node.props.segments : [];
  return (
    <p className={styles.diff}>
      {segments.map((segment, index) => {
        if (segment === null || typeof segment !== 'object' || Array.isArray(segment)) return null;
        const text = shown(segment.text);
        if (segment.op === 'add') {
          return (
            <ins key={index} className={styles.added}>
              {text}
            </ins>
          );
        }
        if (segment.op === 'del') {
          return (
            <del key={index} className={styles.removed}>
              {text}
            </del>
          );
        }
        return <span key={index}>{text}</span>;
      })}
    </p>
  );
}

function UiCallout({ node }: { node: UiNode }): ReactElement {
  const scope = useUiScope();
  const inPanel = useContext(InPanel);
  const tone = node.props.tone === undefined ? 'info' : toneOf(node.props.tone);
  const Icon =
    tone === 'success' ? CircleCheck : tone === 'warning' ? TriangleAlert : tone === 'danger' ? CircleAlert : Info;
  const title = stringProp(node, 'title');
  const text = words(node);
  return (
    <div className={cn(styles.callout, styles.tone)} data-tone={tone} data-flat={inPanel ? '' : undefined}>
      <Icon className={styles.calloutIcon} size={16} strokeWidth={1.75} aria-hidden="true" />
      <div className={styles.calloutBody}>
        {title !== undefined ? <span className={styles.calloutTitle}>{title}</span> : null}
        {text !== '' ? <div className={styles.detail}>{scope.markdown(text)}</div> : null}
      </div>
    </div>
  );
}

const InTab = createContext(false);

function UiTabs({ node, depth }: { node: UiNode; depth: number }): ReactElement | null {
  const scope = useUiScope();
  const inPanel = useContext(InPanel);
  const inTab = useContext(InTab);
  const head = useRef<HTMLDivElement>(null);
  const picked = useChoice(scope.steps, node.id);
  const [today] = useState(() => dayOf(new Date()));
  const tabs = kidsOf(scope.fence.nodes, node, 'Tab');
  const active = tabs.some((tab) => tab.id === picked) ? picked : firstTab(tabs, today);
  if (active === undefined) return null;
  const change = (id: string): void => {
    scope.steps.set(node.id, id);
    // In a page that is scrolled down the next tab shows from its start.
    const row = head.current;
    holdPlace(row);
    const page = row?.closest('[data-ui-page]');
    const from = row?.parentElement?.getBoundingClientRect().top;
    if (row === null || page === null || page === undefined || from === undefined) return;
    page.scrollTop -= row.getBoundingClientRect().top - from;
  };
  return (
    <Tabs value={active} onValueChange={change}>
      <div ref={head} className={styles.tabsHead} data-stays={inPanel || inTab ? undefined : ''}>
        <TabsList aria-label={CHAT.genui.views}>
          {tabs.map((tab) => (
            // A press on the tab that shows holds it: no later tab takes its place.
            <TabsTrigger key={tab.id} value={tab.id} onClick={() => scope.steps.set(node.id, tab.id)}>
              {words(tab, 'label')}
            </TabsTrigger>
          ))}
        </TabsList>
      </div>
      <InTab.Provider value={true}>
        {tabs.map((tab) => (
          // So does the focus in it.
          <TabsContent key={tab.id} value={tab.id} onFocusCapture={() => scope.steps.set(node.id, tab.id)}>
            <div className={cn(styles.column, styles.tab)}>
              <UiKids ids={tab.kids} depth={depth} />
            </div>
          </TabsContent>
        ))}
      </InTab.Provider>
    </Tabs>
  );
}

/** The check beside a control that just sent its message: the fill grows, then the tick draws. */
function SentMark(): ReactElement {
  const [on, setOn] = useState(false);
  useEffect(() => {
    const frame = requestAnimationFrame(() => setOn(true));
    return () => cancelAnimationFrame(frame);
  }, []);
  return (
    <span className={styles.sentMark} aria-hidden="true">
      <CheckMark checked={on} tone="success" />
    </span>
  );
}

/** Choices of 2 to 4 are cards side by side; more go in a list. */
const CARD_CHOICES = 4;

function UiChoice({ node }: { node: UiNode }): ReactElement {
  const scope = useUiScope();
  const promptId = useId();
  const { ref, act } = scope;
  const options = kidsOf(scope.fence.nodes, node, 'Option');
  const prompt = stringProp(node, 'prompt');
  const answered = options.some((option) => scope.sent.has(option.id));
  const canSend = (option: UiNode): boolean =>
    ref !== null && act !== undefined && stringProp(option, 'send') !== undefined && !flag(option, 'disabled');
  const send = (option: UiNode): void => {
    const text = stringProp(option, 'send');
    if (ref === null || act === undefined || text === undefined || flag(option, 'disabled')) return;
    act.send(text, sendEvent(ref, option.id));
  };
  const head =
    prompt !== undefined ? (
      <p id={promptId} className={styles.prompt}>
        {prompt}
      </p>
    ) : null;
  if (options.length > CARD_CHOICES) {
    const picked = options.find((option) => scope.sent.has(option.id))?.id ?? '';
    return (
      <div className={styles.choice}>
        {head}
        <div className={styles.list} data-answered={answered ? '' : undefined}>
          <OptionList
            label={prompt ?? CHAT.genui.choose}
            value={picked}
            onValueChange={(id) => {
              const option = options.find((item) => item.id === id);
              if (option !== undefined) send(option);
            }}
            options={options.map((option) => ({
              value: option.id,
              title: words(option, 'label'),
              note: stringProp(option, 'detail'),
              disabled: !canSend(option),
              trailing: scope.fresh.has(option.id) ? <SentMark /> : undefined,
            }))}
            wrap
            stacked
            wrapTitles
          />
        </div>
      </div>
    );
  }
  return (
    <div
      className={styles.choice}
      role="group"
      aria-labelledby={prompt !== undefined ? promptId : undefined}
      aria-label={prompt !== undefined ? undefined : CHAT.genui.choose}
    >
      {head}
      <div className={styles.tiles}>
        {options.map((option) => (
          <Arrive key={option.id} id={option.id}>
            <ChoiceTile
              node={option}
              picked={scope.sent.has(option.id)}
              answered={answered}
              fresh={scope.fresh.has(option.id)}
              enabled={canSend(option)}
              onPick={() => send(option)}
            />
          </Arrive>
        ))}
      </div>
    </div>
  );
}

/** One option as a card in the choice-card look. A button, not a radio: picking it sends a message. */
function ChoiceTile(props: {
  node: UiNode;
  picked: boolean;
  answered: boolean;
  fresh: boolean;
  enabled: boolean;
  onPick: () => void;
}): ReactElement {
  const still = useStaticMotion();
  const detail = stringProp(props.node, 'detail');
  const dim = !props.enabled || (props.answered && !props.picked);
  return (
    <motion.button
      type="button"
      className={styles.tile}
      data-picked={props.picked ? '' : undefined}
      disabled={!props.enabled}
      onClick={props.onPick}
      initial={false}
      animate={{ opacity: dim ? 0.6 : 1 }}
      whileTap={still || !props.enabled ? undefined : { scale: 0.97 }}
      transition={
        still
          ? { duration: motionTokens.duration.instant }
          : { opacity: motionTokens.spring.smooth, scale: motionTokens.spring.snappy }
      }
    >
      <span className={styles.tileTop}>
        <span className={styles.tileLabel}>{words(props.node, 'label')}</span>
        <span className={styles.tileMark} aria-hidden="true">
          {props.fresh ? <SentMark /> : props.picked ? <Check size={11} strokeWidth={2.5} /> : null}
        </span>
      </span>
      {detail !== undefined ? <span className={styles.tileDetail}>{detail}</span> : null}
      {props.picked ? <span className={styles.srOnly}>{CHAT.genui.sent}</span> : null}
    </motion.button>
  );
}

function UiButton({ node }: { node: UiNode }): ReactElement {
  const scope = useUiScope();
  const { ref, act } = scope;
  const text = stringProp(node, 'send');
  const tone = node.props.tone;
  const enabled = ref !== null && act !== undefined && text !== undefined && !flag(node, 'disabled');
  return (
    <Button
      variant={tone === 'info' ? 'primary' : tone === 'danger' ? 'danger' : 'secondary'}
      disabled={!enabled}
      onClick={() => {
        if (ref === null || act === undefined || text === undefined) return;
        act.send(text, sendEvent(ref, node.id));
      }}
    >
      {words(node, 'label')}
      {scope.fresh.has(node.id) ? <SentMark /> : null}
    </Button>
  );
}

/** The kids of a list that could not be read, under it. */
function BrokenKids({ node, depth }: { node: UiNode; depth: number }): ReactNode {
  const { fence } = useUiScope();
  return <UiKids ids={kidsOf(fence.nodes, node, 'Broken').map((kid) => kid.id)} depth={depth} />;
}

function UiBroken(): ReactElement {
  const scope = useUiScope();
  return <SourceNotice text={CHAT.genui.partFailed} source={scope.source} />;
}

/** A warning with "Show source", which opens the fence's text under it. */
export function SourceNotice(props: { text: string; source: string; action?: ReactNode }): ReactElement {
  const [open, setOpen] = useState(false);
  const still = useStaticMotion();
  const ownHeight = useOwnHeight();
  return (
    <div className={styles.notice}>
      <NoticeLine
        tone="warning"
        text={props.text}
        wrap
        action={
          <span className={styles.noticeActions}>
            {props.action}
            <Button variant="ghost" size="sm" aria-expanded={open} onClick={() => setOpen((value) => !value)}>
              {open ? CHAT.genui.hideSource : CHAT.genui.showSource}
            </Button>
          </span>
        }
      />
      <AnimatePresence initial={false}>
        {open ? (
          <motion.div
            key="source"
            {...ownHeight}
            className={styles.source}
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={still ? { duration: motionTokens.duration.instant } : motionTokens.spring.smooth}
          >
            <CodePanel code={props.source} label={CHAT.genui.source} wrap />
          </motion.div>
        ) : null}
      </AnimatePresence>
    </div>
  );
}
