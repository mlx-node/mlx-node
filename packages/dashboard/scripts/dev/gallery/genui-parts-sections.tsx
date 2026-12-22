import type { UiLive, UiNode } from '@mlx-node/genui/types';
import { useEffect, useMemo, useState, type ReactElement } from 'react';

import { ChatMarkdown } from '../../../ui/src/components/arc-x/chat-markdown/chat-markdown';
import type { LinkRule } from '../../../ui/src/lib/link-rule';
import { uiFromSnapshot } from '../../../ui/src/lib/ui-store';
import { BuiltAnswer, type Built, builtOf } from './genui-sections';

/** A part before its place in the tree is known: `at` gives the ids. */
export interface Part {
  tag: string;
  props?: UiNode['props'];
  text?: string;
  kids?: Part[];
}

export function at(part: Part, id: string): UiNode[] {
  const kids = part.kids ?? [];
  const node: UiNode = { id, tag: part.tag, props: part.props ?? {}, kids: kids.map((_, index) => `${id}/${index}`) };
  if (part.text !== undefined) node.text = part.text;
  return [node, ...kids.flatMap((kid, index) => at(kid, `${id}/${index}`))];
}

export const card = (title: string, ...kids: Part[]): Part => ({ tag: 'Card', props: { title }, kids });
const event = (title: string, time?: string, tone = 'neutral', text?: string): Part => ({
  tag: 'Event',
  props: time === undefined ? { title, tone } : { title, time, tone },
  text,
});
export const check = (bind: string, label: string): Part => ({ tag: 'Check', props: { bind, label } });
export const text = (words: string): Part => ({ tag: 'Text', text: words });

export const NARROW = 340;

/** The same view in the width of the gallery and in the width of a phone. */
export function both(label: string, part: Part, values?: UiLive['values']): Built[] {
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

const step = (code: string, title?: string, note?: string, file?: string): Part => {
  const props: UiNode['props'] = { code };
  if (title !== undefined) props.title = title;
  if (note !== undefined) props.note = note;
  if (file !== undefined) props.file = file;
  return { tag: 'CodeStep', props };
};
const codeSteps = (props: UiNode['props'], ...kids: Part[]): Part => ({ tag: 'CodeSteps', props, kids });

const SAVE = codeSteps(
  { language: 'tsx', file: 'save-button.tsx' },
  step(
    `export function SaveButton() {
  return <button>Save</button>;
}`,
    'Start with a button',
    'A plain button with a fixed label.',
  ),
  step(
    `import { useState } from "react";

export function SaveButton() {
  const [busy, setBusy] = useState(false);
  return <button>Save</button>;
}`,
    'Track the pending state',
    'Import useState and keep a busy flag. It starts as false, because nothing is saved yet, and only the click may turn it on for the time of the request.',
  ),
  step(
    `import { useState } from "react";

export function SaveButton({ onSave }) {
  const [busy, setBusy] = useState(false);
  async function save() {
    setBusy(true);
    await onSave();
    setBusy(false);
  }
  return (
    <button onClick={save}>Save</button>
  );
}`,
    'Save on click',
    'Take an onSave prop and wrap it in the busy flag.',
  ),
  step(
    `import { useState } from "react";

export function SaveButton({ onSave }) {
  const [busy, setBusy] = useState(false);
  async function save() {
    setBusy(true);
    await onSave();
    setBusy(false);
  }
  return (
    <button onClick={save} disabled={busy}>
      {busy ? "Saving" : "Save"}
    </button>
  );
}`,
    'Show progress in the label',
  ),
);

const CHINESE = codeSteps(
  { language: 'python' },
  step(
    `# 读取用户，然后保存
def save(user):
    db.write(user)  # 直接写入`,
    '先写最简单的版本',
    '没有检查，也没有错误处理。',
  ),
  step(
    `# 读取用户，检查以后再保存 👨‍👩‍👧
def save(user):
    if user is None:  # 没有用户
        return False
    db.write(user)  # 直接写入
    return True`,
    '检查用户是否存在',
    '函数现在返回一个布尔值，调用的代码可以知道有没有保存成功。',
  ),
  step(
    `# 读取用户，检查以后再保存 👨‍👩‍👧
def save(user, retries=3):
    if user is None:  # 没有用户
        return False
    for attempt in range(retries):  # 最多重试三次
        if db.write(user): return True
    return False`,
    '失败以后重试',
  ),
);

const LONG = codeSteps(
  { language: 'ts', file: 'packages/server/src/routes/very/deep/in/the/tree/of/the/project/create-session-handler.ts' },
  step(
    `export const handler = async (request: Request) => {
  return Response.json(await createSession(await request.json()));
};`,
    'One line does all',
  ),
  step(
    `export const handler = async (request: Request) => {
  const body = await request.json();
  if (typeof body.user !== "string" || body.user.length === 0) return new Response("A user is needed to make a session", { status: 400 });
  return Response.json(await createSession(body));
};`,
    'Check the body before a session is made, because the store does not check it and a session with no user can never be found again',
    'The new line is wider than the card, so the code scrolls sideways.',
  ),
  step(
    `export const handler = async (request: Request) => {
  const body = await request.json();
  const problem = check(body);
  if (problem) return new Response(problem, { status: 400 });
  return Response.json(await createSession(body));
};`,
    'Move the check out',
  ),
);

const PLAIN = codeSteps(
  { language: 'solidity' },
  step('contract Counter {\n  uint256 count;\n}'),
  step('contract Counter {\n  uint256 public count;\n\n  function add() external { count += 1; }\n}'),
  step(
    'Same words, other order:\n  function add() external { count += 1; }\ncontract Counter {\n  uint256 public count;\n}',
  ),
);

const ONE = codeSteps({ language: 'rust' }, step('fn main() {\n    println!("Only one");\n}'));

const CODE_CARD = card('In a card', text('A walk through one function.'), SAVE, {
  tag: 'Tabs',
  kids: [
    { tag: 'Tab', props: { label: 'Steps' }, kids: [CHINESE] },
    { tag: 'Tab', props: { label: 'Other' }, kids: [text('The picked step is still there when you come back.')] },
  ],
});

const CODE_BROKEN = codeSteps({ language: 'sql' }, step('select 1;', 'It can be read'), {
  tag: 'Broken',
  props: { reason: 'CodeStep needs code' },
});

const TICK_MS = 40;
const LINKS: LinkRule = { mode: 'chat', hosts: new Set() };

const codeOf = (kid: Part): string => (typeof kid.props?.code === 'string' ? kid.props.code : '');

/** The part when `count` letters of all its steps came: only the first step sends code that still grows. */
function grown(part: Part, count: number): Part {
  const kids: Part[] = [];
  let left = count;
  for (const kid of part.kids ?? []) {
    if (left <= 0 && kids.length > 0) break;
    const code = codeOf(kid);
    const partial = left < code.length;
    const props = { ...kid.props, code: !partial ? code : kids.length === 0 ? code.slice(0, left) : '' };
    kids.push({ ...kid, props: partial ? { ...props, partial: true } : props });
    left -= code.length;
  }
  return { ...part, kids };
}

/** Steps that arrive a few letters at a time. */
function GrowingSteps({ part, width }: { part: Part; width?: number }): ReactElement {
  const [count, setCount] = useState(0);
  const total = useMemo(() => (part.kids ?? []).reduce((sum, kid) => sum + codeOf(kid).length, 0), [part]);
  const done = count >= total;
  useEffect(() => {
    if (done) return undefined;
    const timer = setInterval(() => setCount((now) => now + 4), TICK_MS);
    return () => clearInterval(timer);
  }, [done]);
  const ui = useMemo(() => {
    const [entry] = builtOf('growing', at(grown(part, count), '0')).snapshot;
    if (!done) entry.fences[0].meta.status = 'streaming';
    return uiFromSnapshot([entry]).get(1);
  }, [part, count, done]);
  return (
    <div className="gallery-cell" style={{ width }}>
      <span>
        steps that arrive: {Math.min(count, total)} of {total}{' '}
        <button type="button" onClick={() => setCount(0)}>
          Again
        </button>
      </span>
      <ChatMarkdown
        text={'```ui\n<Card/>\n```'}
        streaming={!done}
        links={LINKS}
        ui={ui}
        uiEntry={1}
        uiAct={undefined}
      />
    </div>
  );
}

const CODE: readonly Built[] = [
  ...both('code steps', SAVE),
  ...both('code steps in Chinese', CHINESE),
  ...both('code steps with long lines', LONG),
  ...both('code steps with no titles, in a language with no colors', PLAIN),
  ...both('one code step', ONE),
  ...both('code steps in a card and in tabs', CODE_CARD),
  builtOf('code steps, one cannot be read', at(CODE_BROKEN, '0')),
];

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
      {CODE.map((built) => (
        <BuiltAnswer key={built.label} built={built} />
      ))}
      <GrowingSteps part={SAVE} />
      <GrowingSteps part={CHINESE} width={NARROW} />
      {BUILT.map((built) => (
        <BuiltAnswer key={built.label} built={built} />
      ))}
    </div>
  );
}
