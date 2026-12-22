import type { UiEntry, UiFenceMeta, UiLive, UiNode } from '@mlx-node/genui/types';
import { useEffect, useMemo, useState, type ReactElement } from 'react';

import { ChatMarkdown } from '../../../ui/src/components/arc-x/chat-markdown/chat-markdown';
import { dayOf } from '../../../ui/src/components/arc-x/gen-ui/first-tab';
import type { LinkRule } from '../../../ui/src/lib/link-rule';
import { uiFromSnapshot } from '../../../ui/src/lib/ui-store';
import { at, both, card, check, NARROW, text, type Part } from './genui-parts-sections';
import { BuiltAnswer, builtOf, type Built } from './genui-sections';
import answers from './travel-answers.json';

type Props = UiNode['props'];
type AnswerFence = { meta: UiFenceMeta; nodes: UiNode[]; live?: UiLive };

const part = (tag: string, props: Props, ...kids: Part[]): Part => ({ tag, props, kids });
const item = (label: string, value: string): Part => ({ tag: 'Item', props: { label }, text: value });
const badge = (words: string, tone = 'neutral'): Part => ({ tag: 'Badge', props: { tone }, text: words });
const event = (title: string, props: Props, words?: string, ...kids: Part[]): Part => ({
  tag: 'Event',
  props: { title, tone: 'neutral', ...props },
  text: words,
  kids,
});
const callout = (tone: string, words: string, title?: string): Part => ({
  tag: 'Callout',
  props: title === undefined ? { tone } : { tone, title },
  text: words,
});
const mapLink = (find: string, label = ''): Part => ({ tag: 'MapLink', props: { find }, text: label });

const COVER = part(
  'Cover',
  { title: 'Lisbon and Porto', subtitle: 'Mar 4 to 8, 3 people', tone: 'info' },
  badge('5 days'),
  badge('Cold', 'info'),
  badge('Book the cable car', 'warning'),
);
const COVERS: Part = {
  tag: 'Stack',
  props: { direction: 'column', gap: 'm', align: 'start' },
  kids: [
    ...['neutral', 'info', 'success', 'warning', 'danger'].map((tone) =>
      part('Cover', { title: `A cover in ${tone}`, subtitle: 'With no parts in it', tone }),
    ),
    part('Cover', { title: 'No subtitle and no parts', tone: 'neutral' }),
    part(
      'Cover',
      {
        title:
          'Lisbon and Porto by train with the tram over the hill, the ship on the river, an afternoon at the sea and one very long title',
        subtitle:
          'March 4 to 8, 2027, three people, one bag each, and the shops close at 19:00 so every walk ends before that',
        tone: 'success',
      },
      badge('A badge'),
      { tag: 'Button', props: { send: 'Make it shorter.', tone: 'neutral' }, text: 'Make it shorter' },
      mapLink('Porto'),
      { tag: 'KeyValue', kids: [item('From', 'Zurich'), item('Back', 'March 8, late')] },
    ),
  ],
};

const DAY = part(
  'Timeline',
  {},
  event(
    '缆车 → 山顶',
    { time: '09:00–11:00', by: 'cablecar', tone: 'warning' },
    '早上人少，山顶可以看到整个城市和海。',
  ),
  event('Ship to the south end', { time: '11:15–13:00', by: 'ship', tone: 'info' }),
  event(
    'Walk along the river',
    { time: '13:00–15:45', by: 'walk', tone: 'danger' },
    'About **5 km**, flat, with [the map](https://example.com/shore).',
    callout('danger', 'Leave at 13:00 at the latest. The path has no light.', 'Sunset 18:20'),
    check('water', 'Water and a light rain jacket'),
    check('shoes', 'Shoes with grip'),
    {
      tag: 'Table',
      props: {
        columns: [
          { label: 'Part', align: 'start', unit: null },
          { label: 'Way', align: 'end', unit: 'km' },
        ],
      },
      kids: [
        { tag: 'Row', props: { cells: ['Harbor to the bridge', 1.2], tone: 'neutral' } },
        { tag: 'Row', props: { cells: ['Bridge to the park', 3.8], tone: 'neutral' } },
      ],
    },
    { tag: 'KeyValue', kids: [item('Bus back', 'Every 30 minutes'), item('Last one', '18:10')] },
    mapLink('Ribeira do Porto'),
  ),
  event('Coffee, no way and no time', {}, 'A dot like before.'),
  event('Back to the city', { time: '17:20', by: 'train' }),
  event('Taxi', { time: '19:00', by: 'taxi', tone: 'success' }),
);

const WAYS = part(
  'Timeline',
  {},
  ...['walk', 'bike', 'car', 'taxi', 'bus', 'train', 'metro', 'tram', 'cablecar', 'ship', 'flight'].map((by, index) =>
    event(`By ${by}`, {
      by,
      time: `${String(9 + index)}:00`,
      tone: ['neutral', 'info', 'success', 'warning', 'danger'][index % 5],
    }),
  ),
);

const LONG = card(
  'Long words',
  part(
    'Timeline',
    {},
    event(
      'Fushimi Inari, then a slow walk down through the back streets to the river and dinner near the station',
      { time: 'Late March 2027, before the crowds–two weeks later', by: 'walk', tone: 'info' },
      undefined,
      callout('info', 'A part with no text over it.'),
    ),
    event('Everything after that', { time: '09:00–10:30' }),
  ),
);

const DEEP = card(
  'Day 3',
  part(
    'Tabs',
    {},
    part('Tab', { label: 'Sun' }, DAY),
    part('Tab', { label: 'Rain' }, text('The tile museum, then a long lunch.')),
  ),
);

const TICKETS = card(
  'Bookings',
  part(
    'Ticket',
    { kind: 'flight', title: 'Zurich → Oslo', code: 'ZRH8842', time: 'Fri 5 Mar 2027' },
    item('From', 'Zurich (ZRH)'),
    item('To', 'Oslo (OSL)'),
    item('Seats', '14A, 14B'),
  ),
  part('Ticket', { kind: 'hotel', title: 'Hotel Nord', code: 'N-1209', time: '5 – 7 Mar 2027' }),
  part(
    'Ticket',
    { kind: 'train', title: 'Oslo → Copenhagen → Hamburg → Zurich', time: 'from Sun 7 Mar 2027' },
    item('Rough ride time', '~19 h, not counting changes'),
  ),
  part('Ticket', { kind: 'food', title: 'Dinner at Maaemo, no code and no items', time: '19:30' }),
);
const TICKETS_PAGE: Part = {
  tag: 'Stack',
  props: { direction: 'column', gap: 'l', align: 'start' },
  kids: [
    ...['bus', 'ship', 'car', 'event', 'pass'].map((kind, index) =>
      part(
        'Ticket',
        { kind, title: `A ticket for a ${kind}`, code: `RM/20-41${String(index)}`, time: 'Mar 4, 15:00' },
        item('Room', 'Twin'),
      ),
    ),
    part(
      'Ticket',
      {
        kind: 'hotel',
        title: 'A hotel with a very long name in the old town of Kyoto, close to the river and to the market',
        code: 'CONFIRMATION-0123456789-ABCDEFGHIJKLMNOPQRSTUVWXYZ-0123456789',
        time: 'from Thursday, March 4, 2027, 15:00–Monday, March 8, 2027, 11:00',
      },
      item(
        'A label that is long too',
        'Two twin rooms on the same floor, breakfast included, late check-in after 23:00',
      ),
      item('Nights', ''),
    ),
    part('Ticket', { kind: 'pass', title: 'No code, no time, no items' }),
  ],
};

const day = (label: string, props: Props): Part => ({ tag: 'Day', props: { label, ...props } });
const WEEK = part(
  'Forecast',
  { title: 'Porto', unit: '°C' },
  day('Wed', { sky: 'snow', low: -3, high: 4, rain: 60 }),
  day('Thu', { sky: 'cloud', low: -6, high: 1 }),
  day('Fri', { sky: 'sun', low: 0, high: 9, rain: 0 }),
  day('Sat', { sky: 'storm', low: 2, high: 7, rain: 100 }),
  day('Sun', { low: 1 }),
  day('Mon', { sky: 'fog' }),
);
const SKIES = ['sun', 'partly', 'cloud', 'fog', 'rain', 'storm', 'snow', 'wind'];
const FORTNIGHT = part(
  'Forecast',
  { unit: '°F' },
  ...Array.from({ length: 14 }, (_, index) =>
    day(`Mar ${String(index + 1)}`, {
      sky: SKIES[index % 8],
      low: 28 + ((index * 7) % 11),
      high: 41 + ((index * 5) % 13),
      rain: (index * 17) % 101,
    }),
  ),
);
const HIGHS = part(
  'Forecast',
  { title: 'Only highs', unit: 'degrees' },
  day('Monday, March 1', { high: 11 }),
  day('Tuesday, March 2', { high: 14.5 }),
  day('Wednesday, March 3, the day of the flight', { high: 8 }),
);
const ONE_DAY = card(
  'One day',
  part('Forecast', { title: 'One day', unit: '°C' }, day('Today', { sky: 'partly', low: -1, high: 8, rain: 20 })),
  part('Forecast', { title: 'One number', unit: '°C' }, day('Today', { sky: 'sun', high: 8 })),
);

const LINKS_CARD = card('Maps', mapLink('Kyoto Station'), mapLink('Fushimi Inari Taisha', 'Find the gates'), {
  tag: 'Stack',
  props: { direction: 'row', align: 'start' },
  kids: [
    mapLink('Livraria Lello'),
    mapLink(
      'Mercado do Bolhão',
      'The big market with two floors behind the station, for fruit, bread and the things you forgot',
    ),
  ],
});

function answerOf(name: keyof typeof answers, width?: number): Built {
  const fences = answers[name] as unknown as AnswerFence[];
  return {
    label: `the answer ${name}${width === undefined ? '' : `, ${String(width)} px`}`,
    text: fences.map(() => '```ui\n<Card/>\n```').join('\n\n'),
    snapshot: [
      { e: 1, fences: fences.map((fence, f) => ({ ...fence, f, live: fence.live ?? { values: {}, sent: [] } })) },
    ] as UiEntry[],
    width,
  };
}

const TODAY = dayOf(new Date());
const DAYS = part(
  'Tabs',
  {},
  part('Tab', { label: 'Day 1' }, text('The first one: it shows when no other is meant.')),
  part('Tab', { label: 'Day 2, today', date: TODAY }, text('The one of today: it shows first.')),
  part('Tab', { label: 'Day 3, open', open: true }, text('The one the answer opens.')),
  part('Tab', { label: 'Day 4, a longer name' }, text('Late.')),
);

const LINK_RULE: LinkRule = { mode: 'chat', hosts: new Set() };
const TICK_MS = 120;
/** Letters of a text that come with one tick. */
const LETTERS = 8;

/** The nodes that came after `ticks`: one tag for each tick, and its text a few letters at a time. */
function grown(nodes: readonly UiNode[], ticks: number): UiNode[] {
  const out: UiNode[] = [];
  let left = ticks;
  for (const node of nodes) {
    if (left <= 0) break;
    left -= 1;
    out.push(node.text === undefined ? node : { ...node, text: node.text.slice(0, Math.max(0, left) * LETTERS) });
    left -= Math.ceil((node.text?.length ?? 0) / LETTERS);
  }
  const here = new Set(out.map((node) => node.id));
  return out.map((node) => ({ ...node, kids: node.kids?.filter((kid) => here.has(kid)) }));
}

function GrowingAnswer({ part: whole, width }: { part: Part; width?: number }): ReactElement {
  const [ticks, setTicks] = useState(1);
  const nodes = useMemo(() => at(whole, '0'), [whole]);
  const total = useMemo(
    () => nodes.reduce((sum, node) => sum + 1 + Math.ceil((node.text?.length ?? 0) / LETTERS), 0),
    [nodes],
  );
  const done = ticks > total;
  useEffect(() => {
    if (done) return undefined;
    const timer = setInterval(() => setTicks((now) => now + 1), TICK_MS);
    return () => clearInterval(timer);
  }, [done]);
  const ui = useMemo(() => {
    const [entry] = builtOf('growing', done ? nodes : grown(nodes, ticks)).snapshot;
    if (!done) entry.fences[0].meta.status = 'streaming';
    return uiFromSnapshot([entry]).get(1);
  }, [nodes, ticks, done]);
  return (
    <div className="gallery-cell" data-growing="" style={{ width: width ?? 720 }}>
      <span>
        parts that arrive: {Math.min(ticks, total)} of {total}{' '}
        <button type="button" onClick={() => setTicks(1)}>
          Again
        </button>
      </span>
      <ChatMarkdown
        text={'```ui\n<Card/>\n```'}
        streaming={!done}
        links={LINK_RULE}
        ui={ui}
        uiEntry={1}
        uiAct={undefined}
      />
    </div>
  );
}

const ARRIVES = card('Day 3', COVER, DAY, ...(TICKETS.kids?.slice(0, 2) ?? []), WEEK);

const BUILT: readonly Built[] = [
  ...both('cover', COVER),
  ...both('covers', COVERS),
  ...both('timeline with ways and parts', DAY, { water: true, shoes: false }),
  ...both('all ways', WAYS),
  ...both('long words', LONG),
  builtOf(`timeline in a tab in a card, ${String(NARROW)} px`, at(DEEP, '0'), { water: true, shoes: false }, NARROW),
  ...both('tickets in a card', TICKETS),
  ...both('tickets on the page', TICKETS_PAGE),
  ...both('forecast', WEEK),
  ...both('forecast of 14 days', FORTNIGHT),
  ...both('forecast with only highs', HIGHS),
  ...both('forecast of one day', ONE_DAY),
  ...both('map buttons', LINKS_CARD),
  ...both('days in tabs', DAYS),
  answerOf('t1'),
  answerOf('t1', NARROW),
  answerOf('t3'),
  answerOf('t3', NARROW),
];

export function GenUiTravelSection(): ReactElement {
  return (
    <div className="gallery-stage">
      {BUILT.map((built) => (
        <BuiltAnswer key={built.label} built={built} />
      ))}
      <GrowingAnswer part={ARRIVES} />
      <GrowingAnswer part={ARRIVES} width={NARROW} />
    </div>
  );
}
