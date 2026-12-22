import type { UiLive, UiNode } from '@mlx-node/genui/types';
import type { ReactElement } from 'react';

import { BuiltAnswer, type Built, builtOf } from './genui-sections';

/** A part before its place in the tree is known: `at` gives the ids. */
interface Part {
  tag: string;
  props?: UiNode['props'];
  text?: string;
  kids?: Part[];
}

function at(part: Part, id: string): UiNode[] {
  const kids = part.kids ?? [];
  const node: UiNode = { id, tag: part.tag, props: part.props ?? {}, kids: kids.map((_, index) => `${id}/${index}`) };
  if (part.text !== undefined) node.text = part.text;
  return [node, ...kids.flatMap((kid, index) => at(kid, `${id}/${index}`))];
}

const card = (title: string, ...kids: Part[]): Part => ({ tag: 'Card', props: { title }, kids });
const event = (title: string, time?: string, tone = 'neutral', text?: string): Part => ({
  tag: 'Event',
  props: time === undefined ? { title, tone } : { title, time, tone },
  text,
});
const check = (bind: string, label: string): Part => ({ tag: 'Check', props: { bind, label } });
const text = (words: string): Part => ({ tag: 'Text', text: words });

const NARROW = 340;

/** The same view in the width of the gallery and in the width of a phone. */
function both(label: string, part: Part, values?: UiLive['values']): Built[] {
  return [builtOf(label, at(part, '0'), values), builtOf(`${label}, ${NARROW} px`, at(part, '0'), values, NARROW)];
}

const TIMELINE = card(
  'Kyoto in May',
  {
    tag: 'Timeline',
    kids: [
      event('Land at Kansai', '09:00', 'success', 'Take the **Haruka** train to Kyoto, 75 minutes.'),
      event('Lunch at Nishiki market', '13:00'),
      event(
        'Fushimi Inari, then a slow walk down through the back streets to the river and dinner near the station',
        'Late March 2027, before the crowds',
        'info',
        'Go before 8:00. The [path](https://example.com/inari) is quiet then, and the light under the gates is good for pictures.',
      ),
      event('No time given: the title takes the whole width of the row, up to the edge of the card'),
      event('Rain in the forecast', 'Day 5', 'warning', 'Keep the museum for this day.'),
      event('The flight is full', 'Day 6', 'danger'),
    ],
  },
  { tag: 'Heading', text: 'Steps, on the same grid' },
  {
    tag: 'Steps',
    kids: [
      { tag: 'Step', props: { title: 'Book the flight', status: 'done' } },
      { tag: 'Step', props: { title: 'Book the hotel', status: 'current' }, text: 'Two beds.' },
      { tag: 'Step', props: { title: 'Pack', status: 'todo' } },
    ],
  },
);

const TIMELINE_MANY: Part = {
  tag: 'Timeline',
  kids: Array.from({ length: 50 }, (_, index) =>
    event(`Event ${index + 1}`, `Day ${index + 1}`, ['neutral', 'info', 'success', 'warning', 'danger'][index % 5]),
  ),
};

const CHART: Part = {
  tag: 'Chart',
  props: {
    kind: 'bar',
    title: 'Rain by month',
    unit: 'mm',
    labels: ['Mar', 'Apr', 'May', 'Jun'],
    series: [{ name: 'Kyoto', values: [113, 116, 161, 214] }],
  },
};

const DETAILS = card(
  'Before you go',
  text('Two after each other share one rule and have no gap.'),
  {
    tag: 'Details',
    props: { label: 'What to pack', open: true },
    kids: [check('passport', 'Passport'), check('shoes', 'Walking shoes')],
  },
  { tag: 'Details', props: { label: 'How much does it rain?' }, kids: [text('June is the wettest month.'), CHART] },
  {
    tag: 'Details',
    props: {
      label:
        'A long question that goes on over the end of the line: which of the two passes is cheaper for five nights with one day trip?',
    },
    kids: [
      text('The regional one.'),
      { tag: 'DateField', props: { bind: 'inside', label: 'First day' } },
      { tag: 'Details', props: { label: 'Details in details' }, kids: [text('One more level.')] },
    ],
  },
  { tag: 'Details', props: { label: 'No parts inside' } },
  text('The part after them follows the height.'),
);

const DETAILS_TABS: Part = {
  tag: 'Tabs',
  kids: [
    {
      tag: 'Tab',
      props: { label: 'Pack' },
      kids: [{ tag: 'Details', props: { label: 'What to pack' }, kids: [text('A coat and a hat.')] }],
    },
    { tag: 'Tab', props: { label: 'Money' }, kids: [text('Bring cash.')] },
  ],
};

const DETAILS_STACK: Part = {
  tag: 'Stack',
  props: { direction: 'column', gap: 'l', align: 'start' },
  kids: [
    { tag: 'Details', props: { label: 'First' }, kids: [text('In a Stack with a large gap.')] },
    { tag: 'Details', props: { label: 'Second' }, kids: [text('Also here.')] },
    {
      tag: 'Stack',
      props: { direction: 'row' },
      kids: [
        { tag: 'Details', props: { label: 'Side by side, left' }, kids: [text('Left.')] },
        { tag: 'Details', props: { label: 'Side by side, right' }, kids: [text('Right.')] },
      ],
    },
  ],
};

const RATING = card(
  'Ratings',
  { tag: 'Rating', props: { bind: 'four', label: 'How is this plan?', max: 5 } },
  { tag: 'Rating', props: { bind: 'none', label: 'Not rated yet', max: 5 } },
  { tag: 'Rating', props: { bind: 'ten', label: 'Out of ten', max: 10 } },
  {
    tag: 'Columns',
    kids: [
      { tag: 'Rating', props: { value: 4.3, max: 5, label: 'Sora, 1,204 reviews' } },
      { tag: 'Rating', props: { value: 3.5, max: 5, label: 'Mori' } },
      { tag: 'Rating', props: { value: 8.4, max: 10, label: 'Out of ten' } },
      { tag: 'Rating', props: { value: 0, max: 5, label: 'No reviews' } },
      { tag: 'Rating', props: { value: '—', max: 5, label: 'A value that failed' } },
      { tag: 'Rating', props: { value: 2, max: 3 } },
    ],
  },
);

const RATING_ROW: Part = {
  tag: 'Stack',
  props: { direction: 'row', align: 'center' },
  kids: [
    { tag: 'Rating', props: { value: 4.5, max: 5 } },
    { tag: 'Rating', props: { bind: 'four', label: 'In a row', max: 5 } },
    check('passport', 'A check in a row'),
  ],
};

const THINGS = [
  'Passport',
  'Power adapter',
  'Walking shoes that are already broken in, because there are 11,000 steps on most days and the stairs at the shrine are steep',
  'Rain jacket',
];

const CHECKS = card(
  'Packing list',
  ...Array.from({ length: 20 }, (_, index) => check(`c${index}`, THINGS[index] ?? `Thing number ${index + 1}`)),
);
const CHECK_VALUES = Object.fromEntries(Array.from({ length: 20 }, (_, index) => [`c${index}`, index % 3 === 0]));

const CHECK_NEIGHBORS = card(
  'Neighbors',
  text('One check is a row between other parts.'),
  check('one', 'Include breakfast'),
  { tag: 'Toggle', props: { bind: 'two', label: 'A toggle' } },
  {
    tag: 'Stack',
    props: { direction: 'column', gap: 's', align: 'start' },
    kids: [check('three', 'In a Stack'), check('four', 'In a Stack, second'), check('five', 'In a Stack, third')],
  },
);

const FIELDS = card(
  'Your stay',
  {
    tag: 'Columns',
    kids: [
      {
        tag: 'DateField',
        props: { bind: 'start', label: 'First day, from May 3 to June 10', min: '2027-05-03', max: '2027-06-10' },
      },
      { tag: 'DateField', props: { bind: 'end', label: 'Last day, not set' } },
      { tag: 'TimeField', props: { bind: 'arrive', label: 'Check-in, by 15 minutes', step: 15 } },
    ],
  },
  { tag: 'Select', props: { bind: 'room', label: 'A select, for its look', options: ['Two beds', 'One bed'] } },
  { tag: 'DateField', props: { bind: 'later', label: 'From 2050 on, not set', min: '2050-02-10' } },
  { tag: 'DateField', props: { bind: 'old', label: 'A year under 100', max: '2027-01-15' } },
  { tag: 'TimeField', props: { bind: 'call', label: 'Call, by 30 minutes, not set', step: 30 } },
  { tag: 'TimeField', props: { bind: 'minute', label: 'By the minute', step: 1 } },
  { tag: 'Input', props: { bind: 'start', label: 'The first day as text: the calendar follows it' } },
  { tag: 'Input', props: { bind: 'arrive', label: 'The check-in as text: the reels follow it' } },
);
const FIELD_VALUES: UiLive['values'] = {
  start: '2027-05-31',
  end: '',
  arrive: '16:30',
  room: 'Two beds',
  later: '',
  old: '0099-12-31',
  call: '',
  minute: '07:59',
};

const FIELD_ROW: Part = {
  tag: 'Stack',
  props: { direction: 'row', align: 'end' },
  kids: [
    { tag: 'DateField', props: { bind: 'end', label: 'Date' } },
    { tag: 'TimeField', props: { bind: 'call', label: 'Time', step: 5 } },
    { tag: 'Button', props: { send: 'Book it.', tone: 'info' }, text: 'Book' },
  ],
};

const DEAD = card(
  'Not live: the binds name no state here',
  check('', 'A check'),
  { tag: 'Rating', props: { bind: 3, label: 'A rating with a broken bind' } },
  { tag: 'DateField', props: { label: 'A date' } },
  { tag: 'TimeField', props: { label: 'A time' } },
);

const BUILT: readonly Built[] = [
  ...both('timeline', TIMELINE),
  builtOf('timeline of one event', at({ tag: 'Timeline', kids: [event('Only one', '09:00', 'info')] }, '0')),
  builtOf('timeline of 50 events', at(TIMELINE_MANY, '0'), {}, NARROW),
  ...both('details', DETAILS, { passport: true, shoes: false, inside: '' }),
  ...both('details in a Stack', DETAILS_STACK),
  builtOf('details in tabs', at(DETAILS_TABS, '0')),
  ...both('rating', RATING, { four: 4, none: 0, ten: 7 }),
  ...both('rating and check in a row', RATING_ROW, { four: 4, passport: true }),
  ...both('20 checks', CHECKS, CHECK_VALUES),
  ...both('checks and their neighbors', CHECK_NEIGHBORS, {
    one: true,
    two: true,
    three: true,
    four: false,
    five: false,
  }),
  ...both('date and time fields', FIELDS, FIELD_VALUES),
  ...both('fields in a row', FIELD_ROW, { end: '', call: '' }),
  builtOf('controls that are not live', at(DEAD, '0')),
];

export function GenUiPartsSection(): ReactElement {
  return (
    <div className="gallery-stage">
      {BUILT.map((built) => (
        <BuiltAnswer key={built.label} built={built} />
      ))}
    </div>
  );
}
