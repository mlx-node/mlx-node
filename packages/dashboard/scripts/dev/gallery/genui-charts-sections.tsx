/**
 * Gallery section for the chart parts of generated views: each part in a wide card and at the width of a phone, the edge
 * cases of docs/intelligent-ui-components.md, values that move with a slider, and the first draw of a part that arrives.
 */

import type { UiNode, UiValue } from '@mlx-node/genui/types';
import { type ReactElement, useMemo, useState } from 'react';

import { ChatMarkdown } from '../../../ui/src/components/arc-x/chat-markdown/chat-markdown';
import { Button } from '../../../ui/src/components/arc/button/button';
import type { LinkRule } from '../../../ui/src/lib/link-rule';
import { uiFromSnapshot } from '../../../ui/src/lib/ui-store';
import { BuiltAnswer, builtOf } from './genui-sections';

type Props = { [name: string]: UiValue };

const LINKS: LinkRule = { mode: 'chat', hosts: new Set() };
const PHONE = 340;

function card(title: string, ...kids: UiNode[]): UiNode[] {
  return [{ id: 'c', tag: 'Card', props: { title }, kids: kids.map((kid) => kid.id) }, ...kids];
}

function part(tag: string, props: Props): UiNode[] {
  return [{ id: 'p', tag, props }];
}

function chart(kind: string, props: Props): UiNode[] {
  return part('Chart', { kind, ...props });
}

function flow(title: string, unit: string | undefined, links: [string, string, number][]): UiNode[] {
  const names = [...new Set(links.flatMap(([from, to]) => [from, to]))];
  const columns = names.map(() => 0);
  // The engine sends the columns; the gallery has no engine.
  for (let round = 0; round < names.length; round += 1) {
    for (const [from, to] of links) {
      columns[names.indexOf(to)] = Math.max(columns[names.indexOf(to)], columns[names.indexOf(from)] + 1);
    }
  }
  return part('Flow', {
    title,
    ...(unit === undefined ? {} : { unit }),
    nodes: names.map((name, i) => ({ name, column: columns[i] })),
    links: links.map(([from, to, value]) => ({ from: names.indexOf(from), to: names.indexOf(to), value })),
  });
}

function rings(title: string, list: Props[]): UiNode[] {
  return [
    { id: 'p', tag: 'Rings', props: { title }, kids: list.map((_, i) => `p/${String(i)}`) },
    ...list.map((props, i) => ({ id: `p/${String(i)}`, tag: 'Ring', props })),
  ];
}

function stats(title: string, list: Props[]): UiNode[] {
  return [
    { id: 'c', tag: 'Card', props: { title }, kids: ['r'] },
    { id: 'r', tag: 'Columns', props: {}, kids: list.map((_, i) => `r/${String(i)}`) },
    ...list.map((props, i) => ({ id: `r/${String(i)}`, tag: 'Stat', props })),
  ];
}

const BUDGET: [string, string, number][] = [
  ['Salary', 'Budget', 4000],
  ['Freelance', 'Budget', 1000],
  ['Budget', 'Rent', 1500],
  ['Budget', 'Food', 800],
  ['Budget', 'Savings', 1200],
  ['Budget', 'Other', 1500],
];

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** 40 links over 24 names: 20 sources and goals around 4 hubs. */
const MANY: [string, string, number][] = Array.from({ length: 40 }, (_, i) =>
  i < 20
    ? [`Source ${String(1 + (i % 10))}`, `Hub ${String(1 + (i % 4))}`, 40 + ((i * 37) % 90)]
    : [`Hub ${String(1 + (i % 4))}`, `Goal ${String(1 + ((i * 3) % 10))}`, 30 + ((i * 53) % 110)],
);

interface Case {
  label: string;
  nodes: UiNode[];
}

const CASES: readonly Case[] = [
  {
    label: 'share: whole percents, a money unit',
    nodes: chart('share', {
      title: 'Budget',
      labels: ['Rent', 'Food', 'Savings', 'Other'],
      series: [{ name: 'Cost', values: [1500, 800, 1200, 1500] }],
      unit: '$',
    }),
  },
  {
    label: 'share: one decimal, a long name, a value of 0, a unit of its own line',
    nodes: chart('share', {
      labels: ['Meetings and everything around them, notes included', 'Deep work', 'Mail', 'Nothing'],
      series: [{ name: 'Week', values: [15, 12, 8, 0] }],
      unit: 'hours',
    }),
  },
  {
    label: 'share: 12 parts, three of them very thin',
    nodes: chart('share', {
      title: 'Traffic by month',
      labels: MONTHS,
      series: [{ name: 'Visits', values: [31240, 28110, 1200, 24890, 19030, 90, 17260, 14020, 11980, 3, 6130, 4210] }],
    }),
  },
  {
    label: 'share: a total of 0',
    nodes: chart('share', {
      title: 'Nothing yet',
      labels: ['Rent', 'Food', 'Savings'],
      series: [{ name: 'Cost', values: [0, null, -4] }],
      unit: '$',
    }),
  },
  {
    label: 'share: one part with a value',
    nodes: chart('share', {
      title: 'All of it',
      labels: ['Rent', 'Food'],
      series: [{ name: 'Cost', values: [900, 0] }],
      unit: '$',
    }),
  },
  {
    label: 'radar: two profiles over 5 axes',
    nodes: chart('radar', {
      title: 'Scores out of 10',
      labels: ['Location', 'Rooms', 'Food', 'Quiet', 'Price'],
      series: [
        { name: 'Sora', values: [9, 7, 8, 5, 6] },
        { name: 'Mori', values: [6, 8, 7, 9, 8] },
      ],
      max: 10,
    }),
  },
  {
    label: 'radar: three profiles over 8 axes with long names',
    nodes: chart('radar', {
      title: 'Headphones',
      labels: [
        'Comfort after three hours of use',
        'Noise cancelling',
        'Sound',
        'Battery',
        'Microphone in a noisy street',
        'Weight',
        'App',
        'Price and what comes in the box',
      ],
      series: [
        { name: 'Sony', values: [9, 9, 8, 7, 6, 8, 5, 6] },
        { name: 'Bose', values: [8, 10, 7, 6, 8, 7, 7, 4] },
        { name: 'Sennheiser', values: [7, 6, 10, 12, 4, 5, 8, 7] },
      ],
      max: 10,
      unit: 'points',
    }),
  },
  {
    label: 'radar: one profile over 3 axes',
    nodes: chart('radar', {
      labels: ['Speed', 'Cost', 'Quality'],
      series: [{ name: 'Option A', values: [70, 45, 90] }],
      max: 100,
    }),
  },
  {
    label: 'radar: a profile of zeros',
    nodes: chart('radar', {
      title: 'Before and after',
      labels: ['Reach', 'Trust', 'Price', 'Ease'],
      series: [
        { name: 'After', values: [4, 3, 5, 2] },
        { name: 'Before', values: [0, 0, null, 0] },
      ],
      max: 5,
    }),
  },
  {
    label: 'funnel: 5 stages, short values, a gain',
    nodes: chart('funnel', {
      title: 'Sign-ups',
      labels: ['Visits', 'Sign-up page', 'Trial', 'Invited by a friend', 'Paid'],
      series: [{ name: 'People', values: [48200, 12350, 4200, 4700, 380] }],
    }),
  },
  {
    label: 'funnel: 2 stages, no change',
    nodes: chart('funnel', {
      title: 'Two stages',
      labels: ['Sent', 'Read'],
      series: [{ name: 'Letters', values: [120, 120] }],
      unit: 'letters',
    }),
  },
  {
    label: 'funnel: the thickest stage is not the first, one stage of 0',
    nodes: chart('funnel', {
      title: 'Gain, then nothing',
      labels: ['First', 'Second', 'Third', 'Fourth'],
      series: [{ name: 'Orders', values: [1000, 1120, 0, 40] }],
      unit: '$',
    }),
  },
  {
    label: 'funnel: 8 stages with long names',
    nodes: chart('funnel', {
      title: 'Hiring',
      labels: [
        'Applications from the site and from the people we know',
        'Read',
        'Phone call',
        'First interview',
        'Task at home, about two hours, paid',
        'Second interview',
        'Offer',
        'Hired',
      ],
      series: [{ name: 'People', values: [1240, 980, 210, 120, 64, 31, 9, 6] }],
    }),
  },
  {
    label: 'funnel: all 0',
    nodes: chart('funnel', {
      title: 'Nothing yet',
      labels: ['Visits', 'Trial', 'Paid'],
      series: [{ name: 'People', values: [0, 0, 0] }],
    }),
  },
  { label: 'flow: a small budget', nodes: flow('Where the money goes', '$', BUDGET) },
  { label: 'flow: one link', nodes: flow('One way', 'kWh', [['Solar roof', 'House', 340]]) },
  {
    label: 'flow: four columns, a link that skips one, a long name',
    nodes: flow('Trip', '$', [
      ['Savings', 'Trip', 1800],
      ['Gift', 'Trip', 400],
      ['Trip', 'Flights', 980],
      ['Trip', 'Hotel near the old harbor', 720],
      ['Trip', 'Food', 500],
      ['Food', 'Restaurants', 360],
      ['Food', 'Markets', 140],
      ['Savings', 'Markets', 60],
    ]),
  },
  { label: 'flow: 40 links and 24 names', nodes: flow('Many ways', 'users', MANY) },
  {
    label: 'flow: 23 names in one column',
    nodes: flow(
      'All the parts',
      'g',
      Array.from({ length: 23 }, (_, i) => ['Dough', `Ingredient ${String(i + 1)}`, 5 + ((i * 41) % 97)]),
    ),
  },
  {
    label: 'flow: a chain of 9 names, wider than its card',
    nodes: flow(
      'Chain',
      undefined,
      Array.from({ length: 8 }, (_, i) => [
        `Step number ${String(i + 1)}`,
        `Step number ${String(i + 2)}`,
        900 - i * 80,
      ]),
    ),
  },
  {
    label: 'rings: three goals, one over 100%',
    nodes: rings('A day on foot', [
      { label: 'Steps', value: 11200, max: 10000, unit: 'steps' },
      { label: 'Distance', value: 6.2, max: 8, unit: 'km' },
      { label: 'Active', value: 48, max: 60, unit: 'min' },
    ]),
  },
  {
    label: 'rings: four goals, 0, almost full, over 200%, a long name',
    nodes: rings('Four goals', [
      { label: 'Saved for the trip to Lisbon and for the days after it', value: 1996, max: 2000, unit: '$' },
      { label: 'Read', value: 0, max: 12, unit: 'books' },
      { label: 'Runs', value: 23, max: 10 },
      { label: 'Words', value: 4, max: 10000 },
    ]),
  },
  { label: 'rings: one goal', nodes: rings('', [{ label: 'Tasks done', value: 17, max: 40, unit: 'tasks' }]) },
  {
    label: 'rings: a value that failed',
    nodes: rings('Failed', [
      { label: 'Water', value: '—', max: 8, unit: 'cups' },
      { label: 'Sleep', value: 8, max: 8, unit: 'h' },
    ]),
  },
  {
    label: 'stat: a trend beside the value, with a tone, all equal, 2 numbers, 60 numbers, none',
    nodes: stats('A week of numbers', [
      { label: 'Price a night', value: 144, unit: '$', delta: '+12', trend: [118, 121, 119, 126, 132, 129, 138, 144] },
      { label: 'Load', value: 72, unit: '%', tone: 'warning', trend: [40, 44, 47, 60, 66, 72] },
      { label: 'Even', value: 5, trend: [5, 5, 5, 5] },
    ]),
  },
  {
    label: 'stat: narrow ones have it under the value',
    nodes: stats('Six numbers', [
      { label: 'Two', value: 12480, unit: '$', delta: '-3%', tone: 'danger', trend: [14100, 12480] },
      {
        label: 'Sixty',
        value: 61,
        unit: 'ms',
        trend: Array.from({ length: 60 }, (_, i) => 50 + Math.round(12 * Math.sin(i / 5) + (i % 7))),
      },
      { label: 'None', value: 5 },
      { label: 'Users', value: 8200, tone: 'success', delta: '+4%', trend: [10, 40, 30, 60, 64] },
    ]),
  },
  {
    label: 'in a card: the chart has no card of its own, and its title is not said twice',
    nodes: card(
      'Budget',
      ...chart('share', {
        title: 'Budget',
        labels: ['Rent', 'Food', 'Savings', 'Other'],
        series: [{ name: 'Cost', values: [1500, 800, 700, 1200] }],
        unit: '$',
      }),
      { ...flow('Where it goes', '$', BUDGET)[0]!, id: 'f' },
    ),
  },
];

const STEPS = 100;

/** The parts whose values the slider moves. `x` goes from 0 to 1. */
function moving(x: number): UiNode[] {
  const rent = Math.round(3000 * x);
  return card(
    'Rent moves everything',
    {
      id: 'share',
      tag: 'Chart',
      props: {
        kind: 'share',
        labels: ['Rent', 'Food', 'Savings', 'Other'],
        series: [{ name: 'Cost', values: [rent, 800, 700, 1200] }],
        unit: '$',
      },
    },
    {
      id: 'radar',
      tag: 'Chart',
      props: {
        kind: 'radar',
        labels: ['Space', 'Quiet', 'Price', 'Way to work', 'Light'],
        series: [
          { name: 'This one', values: [2 + 8 * x, 4 + 4 * x, 10 - 9 * x, 6, 3 + 6 * x] },
          { name: 'Now', values: [5, 5, 6, 8, 4] },
        ],
        max: 10,
      },
    },
    {
      id: 'funnel',
      tag: 'Chart',
      props: {
        kind: 'funnel',
        labels: ['Flats', 'In reach', 'Free in May', 'Seen'],
        series: [{ name: 'Flats', values: [420, Math.round(20 + 380 * x), Math.round(200 * x), Math.round(24 * x)] }],
      },
    },
    {
      ...flow(
        '',
        '$',
        rent > 0
          ? BUDGET.map((l) => (l[1] === 'Rent' ? [l[0], l[1], rent] : l))
          : BUDGET.filter((l) => l[1] !== 'Rent'),
      )[0]!,
      id: 'flow',
    },
    { id: 'rings', tag: 'Rings', props: {}, kids: ['g1', 'g2'] },
    {
      id: 'stat',
      tag: 'Stat',
      props: { label: 'Rent', value: rent, unit: '$', trend: [900, 1000, 1100, 1300, 1250, Math.max(200, rent)] },
    },
  ).concat([
    { id: 'g1', tag: 'Ring', props: { label: 'Limit used', value: rent, max: 2000, unit: '$' } },
    { id: 'g2', tag: 'Ring', props: { label: 'Rooms', value: Math.round(5 * x), max: 4, unit: 'rooms' } },
  ]);
}

/** One view that the gallery feeds: a slider for the values, and a button that lets it arrive again. */
function MovingView({ width }: { width?: number }): ReactElement {
  const [step, setStep] = useState(50);
  const [run, setRun] = useState(0);
  const [settled, setSettled] = useState(true);
  const built = useMemo(() => builtOf('moving', moving(step / STEPS)), [step]);
  const ui = useMemo(() => {
    const entries = uiFromSnapshot(
      built.snapshot.map((entry) => ({
        ...entry,
        fences: entry.fences.map((fence) => ({
          ...fence,
          meta: settled ? fence.meta : { ...fence.meta, status: 'streaming' as const },
        })),
      })),
    );
    return entries.get(1);
  }, [built, settled]);
  return (
    <div className="gallery-cell" style={width === undefined ? undefined : { width }}>
      <span>values that move, and the first draw</span>
      <span style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <input
          type="range"
          aria-label="Values"
          min={0}
          max={STEPS}
          value={step}
          onChange={(event) => setStep(Number(event.currentTarget.value))}
        />
        <Button
          size="sm"
          onClick={() => {
            setSettled(false);
            setRun((now) => now + 1);
          }}
        >
          Draw again
        </Button>
      </span>
      <div style={{ maxWidth: 720 }}>
        <ChatMarkdown key={run} text={built.text} streaming={false} links={LINKS} ui={ui} uiEntry={1} />
      </div>
    </div>
  );
}

export function GenUiChartsSection(): ReactElement {
  return (
    <div className="gallery-stage" data-gallery-charts="">
      <MovingView />
      <MovingView width={PHONE} />
      {CASES.flatMap(({ label, nodes }) => [
        <BuiltAnswer key={label} built={builtOf(label, nodes)} />,
        <BuiltAnswer key={`${label}, phone`} built={builtOf(`${label} · 340 px`, nodes, {}, PHONE)} />,
      ])}
    </div>
  );
}
