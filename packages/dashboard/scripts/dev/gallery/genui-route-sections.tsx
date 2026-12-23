import type { UiFenceMeta, UiNode, UiOp } from '@mlx-node/genui/types';
import { useEffect, useMemo, useState, type ReactElement } from 'react';

import { ChatMarkdown } from '../../../ui/src/components/arc-x/chat-markdown/chat-markdown';
import type { LinkRule } from '../../../ui/src/lib/link-rule';
import { applyUiOps, uiFromSnapshot, type UiEntries } from '../../../ui/src/lib/ui-store';
import { BuiltAnswer, type Built, builtOf } from './genui-sections';

/** `travel-answers.json`: the views of real answers of the local model. `route-streams.json`: the calls of two maps. */
type Answers = Readonly<Record<string, readonly { meta: UiFenceMeta; nodes: UiNode[] }[]>>;
type Streams = Readonly<Record<string, readonly UiOp[][]>>;
interface Recording {
  steps: { call: string; result: { ops?: UiOp[] } }[];
}

const FILES = import.meta.glob<unknown>(['./travel-answers.json', './route-streams.json'], {
  eager: true,
  import: 'default',
});
const ANSWERS = FILES['./travel-answers.json'] as Answers;
const STREAMS = FILES['./route-streams.json'] as Streams;
const [TRAVEL] = Object.values(
  import.meta.glob<Recording>('../../../../../crates/mlx-genui/fixtures/ui-travel.json', {
    eager: true,
    import: 'default',
  }),
);

const NARROW = 340;
const LINKS: LinkRule = { mode: 'chat', hosts: new Set() };
/** A call each: the model writes about 14 letters in it. */
const CALL_MS = 120;

/** The nodes of the first route of an answer, the route first. */
function routeOf(name: string): UiNode[] {
  for (const { nodes } of ANSWERS[name] ?? []) {
    const route = nodes.find((node) => node.tag === 'Route');
    if (route !== undefined) return nodes.filter(({ id }) => id === route.id || id.startsWith(`${route.id}/`));
  }
  throw new Error(`No route in ${name}`);
}

function both(label: string, nodes: UiNode[]): Built[] {
  return [builtOf(label, nodes), builtOf(`${label}, ${NARROW} px`, nodes, {}, NARROW)];
}

interface MadeStop {
  name: string;
  x?: number;
  y?: number;
  props?: UiNode['props'];
  text?: string;
}

/** A route by hand: a name that comes again is the same place. */
function made(title: string, height: number | undefined, stops: readonly MadeStop[], areas?: UiNode['props'][string]) {
  const names = [...new Set(stops.map((stop) => stop.name))];
  const nodes: UiNode[] = [
    {
      id: '0',
      tag: 'Route',
      props: {
        title,
        stops: stops.map((stop, i) => ({ id: `0/${i}`, place: names.indexOf(stop.name) })),
        places: names.map((name): UiNode['props'] => {
          const { x, y } = stops.find((stop) => stop.name === name)!;
          return x === undefined || y === undefined ? { name } : { name, x, y };
        }),
        ...(height === undefined ? {} : { height }),
        ...(areas === undefined ? {} : { areas }),
      },
      kids: stops.map((_, i) => `0/${i}`),
    },
  ];
  stops.forEach(({ name, props, text }, i) => {
    nodes.push({
      id: `0/${i}`,
      tag: 'Stop',
      props: { name, tone: 'neutral', find: name, ...props },
      kids: text === undefined ? [] : [`0/${i}/0`],
    });
    if (text !== undefined) nodes.push({ id: `0/${i}/0`, tag: 'Text', props: {}, text });
  });
  return nodes;
}

const NO_MAP = made('No positions: chips and a card', undefined, [
  { name: 'Station', props: { time: '09:00' }, text: 'Leave the bags in a locker.' },
  { name: 'Old bridge', props: { by: 'walk', leg: '12 min' }, text: 'The light is best in the morning.' },
  { name: 'Market hall', props: { by: 'tram' } },
  { name: 'Station', props: { by: 'bus', leg: '8 min', time: '15:30' } },
]);

const WAYS = ['walk', 'bike', 'car', 'bus', 'train', 'metro', 'cablecar', 'ship', 'flight'] as const;

const EVERY_WAY = made(
  'Every way to travel',
  0.6,
  ['Start', ...WAYS].map((name, i): MadeStop => ({
    name,
    x: 0.12 + 0.19 * (Math.floor(i / 2) % 5),
    y: i % 4 === 0 || i % 4 === 3 ? 0.12 : 0.48,
    props: i === 0 ? {} : { by: WAYS[i - 1], leg: `${5 * i} min`, tone: ['neutral', 'info', 'success'][i % 3] },
  })),
);

const MANY = made(
  'Twenty-four stops',
  0.72,
  Array.from({ length: 24 }, (_, i): MadeStop => ({
    name: `Stop with a name ${i + 1}`,
    x: 0.1 + 0.155 * (Math.floor(i / 4) % 2 === 0 ? i % 4 : 3 - (i % 4)) + 0.04 * (i % 3) + (i > 11 ? 0.15 : 0),
    y: 0.07 + 0.11 * Math.floor(i / 4),
    props: i === 0 ? {} : { by: WAYS[i % 9], leg: `${i} min` },
    text: `Words of stop ${i + 1}.`,
  })),
);

const LONG = made(
  'Names that do not fit anywhere, in a title that goes on over the end of the line and takes a second one',
  0.5,
  [
    { name: 'The Metropolitan Museum of Art, the entrance on the side of the park', x: 0.2, y: 0.16 },
    {
      name: '东京都立中央图书馆（有栖川宫纪念公园）正门入口处',
      x: 0.8,
      y: 0.2,
      props: { by: 'train', leg: '1 hour 25 min with a change at the central station', time: '10:00–12:30' },
      text: 'A long way to come here.',
    },
    {
      name: 'Donaudampfschifffahrtsgesellschaftskapitänskajüte',
      x: 0.52,
      y: 0.4,
      props: { by: 'ship', time: 'Late in the afternoon', tone: 'warning' },
    },
  ],
);

const AREAS = made(
  'Areas over the edge',
  0.55,
  [
    { name: 'Pier', x: 0.24, y: 0.3 },
    { name: 'Island', x: 0.62, y: 0.42, props: { by: 'ship', leg: '40 min' } },
    { name: 'Forest gate', x: 0.8, y: 0.12, props: { by: 'ship', leg: '25 min' } },
  ],
  [
    {
      kind: 'water',
      name: 'The inland sea',
      shape: [
        [-0.4, 0.2],
        [0.3, 0.24],
        [0.6, 0.18],
        [1.4, 0.3],
        [1.5, 1.2],
        [-0.5, 1.1],
      ],
    },
    {
      kind: 'park',
      name: 'Forest',
      shape: [
        [0.7, -0.3],
        [1.3, -0.3],
        [1.3, 0.2],
        [0.74, 0.16],
      ],
    },
    {
      kind: 'park',
      name: 'A park too small for its name',
      shape: [
        [0.4, 0.05],
        [0.46, 0.05],
        [0.45, 0.12],
      ],
    },
  ],
);

function inCard(title: string, nodes: UiNode[]): UiNode[] {
  const inner = nodes.map((node) => ({
    ...node,
    id: `0/${node.id}`,
    kids: node.kids?.map((id) => `0/${id}`),
    props:
      node.tag === 'Route' && Array.isArray(node.props.stops)
        ? {
            ...node.props,
            stops: (node.props.stops as { id: string; place: number }[]).map((s) => ({ ...s, id: `0/${s.id}` })),
          }
        : node.props,
  }));
  const text: UiNode = { id: '0/text', tag: 'Text', props: {}, text: 'A map in a card stands on its own.' };
  return [{ id: '0', tag: 'Card', props: { title }, kids: ['0/text', inner[0].id] }, text, ...inner];
}

const BUILT: readonly Built[] = [
  ...['t1', 't2', 't3', 't4', 't5', 't6'].flatMap((name) => both(`map ${name}`, routeOf(name))),
  ...both('map by hand: every way', EVERY_WAY),
  ...both('map by hand: areas over the edge', AREAS),
  ...both('map by hand: 24 stops', MANY),
  ...both('map by hand: long names', LONG),
  ...both('map by hand: no positions', NO_MAP),
  ...both('map in a card', inCard('A day in Lisbon', routeOf('t2'))),
];

const nothing: UiEntries = uiFromSnapshot(undefined);

/** A map while its answer comes, call by call. */
function GrowingRoute({ name, width }: { name: string; width?: number }): ReactElement {
  const calls = STREAMS[name];
  const [state, setState] = useState({ at: 0, ui: nothing });
  const done = state.at >= calls.length;
  useEffect(() => {
    if (done) return undefined;
    const timer = setInterval(() => {
      setState((now) => (now.at >= calls.length ? now : { at: now.at + 1, ui: applyUiOps(now.ui, calls[now.at]) }));
    }, CALL_MS);
    return () => clearInterval(timer);
  }, [done, calls]);
  return (
    <div className="gallery-cell" style={{ width }}>
      <span>
        map {name} that grows{width === undefined ? '' : `, ${width} px`}: call {state.at} of {calls.length}{' '}
        <button type="button" onClick={() => setState({ at: 0, ui: nothing })}>
          Again
        </button>
      </span>
      <ChatMarkdown
        text={'```ui\n<Card/>\n```'}
        streaming={!done}
        links={LINKS}
        ui={state.ui.get(1)}
        uiEntry={1}
        uiAct={undefined}
      />
      <p>The words under the view.</p>
    </div>
  );
}

/** The recording at its end: a check takes a stop away. */
function RainRoute({ width }: { width?: number }): ReactElement {
  const [dry, wet] = useMemo(() => {
    let ui = nothing;
    for (const step of TRAVEL.steps) if (step.call === 'update') ui = applyUiOps(ui, step.result.ops);
    const rain = TRAVEL.steps.find((step) => step.call === 'input');
    return [ui, applyUiOps(ui, rain?.result.ops)];
  }, []);
  const [rains, setRains] = useState(false);
  const entry = (rains ? wet : dry).get(3);
  const ui = entry && {
    fences: entry.fences
      .slice(0, 1)
      .map((fence) => ({ ...fence, meta: { ...fence.meta, head: '<Card/>', key: '1:0:rain' } })),
  };
  return (
    <div className="gallery-cell" style={{ width }}>
      <span>
        recording ui-travel{width === undefined ? '' : `, ${width} px`}{' '}
        <button type="button" onClick={() => setRains((now) => !now)}>
          {rains ? 'It is dry' : 'It rains'}
        </button>
      </span>
      <ChatMarkdown
        text={'```ui\n<Card/>\n```'}
        streaming={false}
        links={LINKS}
        ui={ui}
        uiEntry={1}
        uiAct={undefined}
      />
    </div>
  );
}

export function GenUiRouteSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <GrowingRoute name="t1" />
      <GrowingRoute name="t5" />
      <GrowingRoute name="t5" width={NARROW} />
      <RainRoute />
      <RainRoute width={NARROW} />
      {BUILT.map((built) => (
        <BuiltAnswer key={built.label} built={built} />
      ))}
    </div>
  );
}
