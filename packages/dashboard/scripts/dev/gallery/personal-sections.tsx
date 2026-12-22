/**
 * Gallery sections for the parts of Personal, each with usual, long and empty content. A fixed clock keeps the pictures
 * the same from day to day; only the memory rows and the status clock read the real one.
 */

import { Bell, Eye, ListTodo } from 'lucide-react';
import { type ReactElement, type ReactNode, useState } from 'react';

import {
  ActivityFeed,
  type ActivityFeedProps,
  type FeedChange,
  type FeedFilter,
  type FeedItem,
  type FeedRun,
} from '../../../ui/src/components/arc-x/activity-feed/activity-feed';
import { AgentPlan, type AgentPlanProps } from '../../../ui/src/components/arc-x/agent-plan/agent-plan';
import {
  AgentRoutines,
  type RoutineDraft,
  type RoutineItem,
  type RoutineResult,
  type RoutineRun,
} from '../../../ui/src/components/arc-x/agent-routines/agent-routines';
import {
  emptyRoutineDraft,
  NextTimes,
  RoutineForm,
} from '../../../ui/src/components/arc-x/agent-routines/routine-form';
import { AgentStatus, type AgentStatusLine } from '../../../ui/src/components/arc-x/agent-status/agent-status';
import { CatchUp } from '../../../ui/src/components/arc-x/catch-up/catch-up';
import { MemoryAddRow } from '../../../ui/src/components/arc-x/memory-notes/memory-add';
import { type MemoryArrival, MemoryGroups } from '../../../ui/src/components/arc-x/memory-notes/memory-groups';
import { type MemoryChange, MemoryLearned } from '../../../ui/src/components/arc-x/memory-notes/memory-learned';
import { MemoryPill } from '../../../ui/src/components/arc-x/memory-notes/memory-pill';
import type { MemoryNote } from '../../../ui/src/components/arc-x/memory-notes/memory-row';
import { MemoryLearn, MemoryToolbar } from '../../../ui/src/components/arc-x/memory-notes/memory-toolbar';
import { MEMORY_KINDS } from '../../../ui/src/components/arc-x/memory-notes/memory-words';
import {
  NotificationPreferences,
  type NotificationPreferencesSave,
  type NotificationPreferencesValue,
} from '../../../ui/src/components/arc-x/notification-preferences/notification-preferences';
import {
  type OnboardingAnswers,
  OnboardingSurvey,
} from '../../../ui/src/components/arc-x/onboarding-survey/onboarding-survey';
import { Panel } from '../../../ui/src/components/arc-x/panel/panel';
import {
  ResponseFeedback,
  type ResponseFeedbackState,
} from '../../../ui/src/components/arc-x/response-feedback/response-feedback';
import { type CardSource, SourceCards } from '../../../ui/src/components/arc-x/source-cards/source-cards';
import { type StarterPrompt, StarterPrompts } from '../../../ui/src/components/arc-x/starter-prompts/starter-prompts';
import { UndoToast } from '../../../ui/src/components/arc-x/undo-toast/undo-toast';
import { Button } from '../../../ui/src/components/arc/button/button';
import { ChipGroup } from '../../../ui/src/components/arc/chip-group/chip-group';
import { EmptyState } from '../../../ui/src/components/arc/empty-state/empty-state';
import { StatusDot } from '../../../ui/src/components/arc/status-dot/status-dot';
import { Textarea } from '../../../ui/src/components/arc/textarea/textarea';
import { TimePicker } from '../../../ui/src/components/arc/time-picker/time-picker';
import { ToggleGroup } from '../../../ui/src/components/arc/toggle-group/toggle-group';

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
/** A Tuesday. */
const NOW = new Date(2026, 11, 22, 14, 35).getTime();
const NARROW = 328;

const nothing = (): void => undefined;
const soon = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 600));
const fails = (words: string) => async (): Promise<never> => {
  await soon();
  throw new Error(words);
};

const LONG_TITLE =
  'Compare the prices of the four graphics cards on my list and say which one went down the most since last week';
const LONG_WORD = 'https://www.example.com/a/very/long/address/without/a/single/space/that/has/to/break/somewhere';

function Cell({ label, width, children }: { label: string; width?: number; children: ReactNode }): ReactElement {
  return (
    <div className="gallery-cell" style={{ width, maxWidth: '100%', minWidth: 0 }}>
      <span>{label}</span>
      {children}
    </div>
  );
}

const TOP = { alignItems: 'flex-start' } as const;

// ---- Routines ----------------------------------------------------------------------------------------------------

const RESULTS: readonly RoutineResult[] = ['told', 'quiet', 'told', 'brief', 'failed', 'told', 'missed', 'told'];

function routineRun({ ago = 6 * HOUR, ...over }: Partial<RoutineRun> & { ago?: number } = {}): RoutineRun {
  return {
    id: 'run-1',
    cause: 'time',
    state: 'done',
    createdAt: NOW - ago,
    startedAt: NOW - ago,
    endedAt: NOW - ago + 64_000,
    result: 'told',
    why: 'Three articles, one on solid state cells.',
    sessionId: 'session-1',
    ...over,
  };
}

function routine(over: Partial<RoutineItem> & Pick<RoutineItem, 'id' | 'title'>): RoutineItem {
  return {
    kind: 'routine',
    state: 'on',
    task: 'Find three good articles on battery research from the last day.',
    quote: 'every weekday give me three things to read on batteries',
    tellWhen: '',
    stopWhen: '',
    reads: 'web',
    delivery: 'message',
    plan: { type: 'week', days: ['mon', 'tue', 'wed', 'thu', 'fri'], time: '08:00', every: 1, from: '2026-12-21' },
    target: null,
    atNight: false,
    when: 'Weekdays at 08:00',
    nextAt: new Date(2026, 11, 23, 8).getTime(),
    pausedUntil: null,
    live: null,
    waiting: null,
    problem: null,
    last: routineRun(),
    ticks: RESULTS.map((result, i) => ({ id: `tick-${i}`, at: NOW - (RESULTS.length - i) * DAY, result })),
    ...over,
  };
}

const ROUTINES: readonly RoutineItem[] = [
  routine({ id: 'reading', title: 'Morning reading' }),
  routine({
    id: 'review',
    title: 'Weekly review',
    reads: 'private',
    delivery: 'brief',
    when: 'Fridays at 16:00',
    nextAt: new Date(2026, 11, 25, 16).getTime(),
    waiting: 'battery',
  }),
  routine({
    id: 'prices',
    title: 'GPU prices',
    when: 'Every day at 07:30',
    live: routineRun({
      id: 'run-live',
      state: 'running',
      ago: 40_000,
      endedAt: null,
      result: null,
      why: '',
    }),
  }),
  routine({ id: 'paused', title: 'Language practice', state: 'paused', nextAt: null, when: 'Every day at 19:00' }),
  routine({
    id: 'tickets',
    kind: 'monitor',
    title: 'Tickets for Friday',
    reads: 'nothing',
    tellWhen: 'there are two seats next to each other',
    target: { type: 'page', url: 'https://theatre.example.com/tickets/friday', lookFor: 'available' },
    plan: { type: 'every', minutes: 60 },
    when: 'Every hour',
    nextAt: NOW + 25 * MINUTE,
    checkedAt: NOW - 35 * MINUTE,
    changedAt: NOW - 50 * HOUR,
  }),
  routine({
    id: 'broken',
    kind: 'monitor',
    title: 'Timetable page',
    state: 'paused',
    target: { type: 'page', url: 'https://school.example.org/timetable', lookFor: null },
    plan: { type: 'every', minutes: 180 },
    when: 'Every 3 hours',
    nextAt: null,
    problem: 'The page asks for a sign-in now, so it cannot be read.',
    last: routineRun({ result: 'failed', state: 'failed', why: 'The page asks for a sign-in.' }),
  }),
  routine({
    id: 'call',
    kind: 'reminder',
    title: 'Call the school',
    task: '',
    reads: 'nothing',
    plan: { type: 'once', at: NOW + 30 * MINUTE },
    when: 'Once, today at 15:05',
    nextAt: NOW + 30 * MINUTE,
    last: null,
    ticks: [],
  }),
];

const LONG_ROUTINES: readonly RoutineItem[] = [
  routine({
    id: 'long',
    title: LONG_TITLE,
    task: `${LONG_TITLE}. Read ${LONG_WORD} first, then the other three pages, and write down each price with its date.`,
    when: 'Every second week on Monday, Wednesday and Friday at 08:00',
    tellWhen: 'one of the four prices went down by more than ten percent, or a card is sold out at every shop',
    stopWhen: 'I bought one of them, or the new generation is in the shops',
  }),
  routine({
    id: 'long-monitor',
    kind: 'monitor',
    title: LONG_WORD,
    reads: 'nothing',
    target: { type: 'page', url: LONG_WORD, lookFor: null },
    plan: { type: 'every', minutes: 60 },
    when: 'Every hour',
    nextAt: NOW + 25 * MINUTE,
  }),
];

const RUNS: readonly RoutineRun[] = [
  routineRun(),
  routineRun({ id: 'run-2', result: 'quiet', why: 'Nothing new since yesterday.', ago: 30 * HOUR }),
  routineRun({
    id: 'run-3',
    result: 'failed',
    state: 'failed',
    why: 'Three pages did not answer. It tries again at the next time.',
    ago: 54 * HOUR,
  }),
];

interface RoutinesDemoProps {
  items: readonly RoutineItem[];
  open?: string | null;
  runs?: readonly RoutineRun[];
  paused?: boolean;
}

function RoutinesDemo({ items: initial, open = null, runs, paused = false }: RoutinesDemoProps): ReactElement {
  const [items, setItems] = useState(initial);
  const [openId, setOpenId] = useState(open);
  return (
    <AgentRoutines
      items={items}
      now={NOW}
      openId={openId}
      onOpenChange={setOpenId}
      runs={runs}
      current={{ runId: 'run-live', step: 'Reads two pages' }}
      pause={paused ? { until: NOW + 2 * HOUR } : null}
      home="/Users/me"
      onToggle={(item, on) =>
        setItems((now) => now.map((each) => (each.id === item.id ? { ...each, state: on ? 'on' : 'paused' } : each)))
      }
      onRun={nothing}
      onStop={nothing}
      onEdit={nothing}
      onDelete={(item) => setItems((now) => now.filter((each) => each.id !== item.id))}
      onOpenRun={nothing}
      empty={
        <EmptyState
          title="No routines yet"
          description="Ask for one in the chat, or make one here."
          action={<Button size="sm">New</Button>}
        />
      }
    />
  );
}

export function AgentRoutinesSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <Cell label="a routine open with its last runs">
        <RoutinesDemo items={ROUTINES} open="reading" runs={RUNS} />
      </Cell>
      <Cell label="long words, the runs still load">
        <RoutinesDemo items={LONG_ROUTINES} open="long" />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow, everything paused" width={NARROW}>
          <RoutinesDemo items={ROUTINES.slice(3)} open="tickets" runs={RUNS.slice(0, 1)} paused />
        </Cell>
        <Cell label="empty" width={NARROW}>
          <RoutinesDemo items={[]} />
        </Cell>
      </div>
    </div>
  );
}

const NEXT = [NOW + 3 * HOUR, NOW + 27 * HOUR, NOW + 51 * HOUR];

function FormDemo({ start, problem }: { start: RoutineDraft; problem?: string }): ReactElement {
  const [draft, setDraft] = useState(start);
  return (
    <RoutineForm
      value={draft}
      onChange={setDraft}
      now={NOW}
      kinds={['routine', 'monitor', 'reminder', 'task']}
      preview={<NextTimes now={NOW} times={NEXT} />}
      problem={problem}
      onPickFolder={() => Promise.resolve('/Users/me/Documents/Invoices')}
      onSubmit={nothing}
      onCancel={nothing}
      autoFocus={false}
    />
  );
}

export function RoutineFormSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <Cell label="new, empty">
        <FormDemo start={emptyRoutineDraft('routine', NOW)} />
      </Cell>
      <Cell label="a monitor with long words and a problem">
        <FormDemo
          start={{
            ...emptyRoutineDraft('monitor', NOW),
            title: LONG_TITLE,
            task: `${LONG_TITLE}.`,
            tellWhen: 'one of the four prices went down by more than ten percent',
            target: { type: 'page', url: LONG_WORD, lookFor: 'price' },
          }}
          problem="This page cannot be read without a sign-in."
        />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow, a reminder" width={NARROW}>
          <FormDemo start={{ ...emptyRoutineDraft('reminder', NOW), title: 'Call the school' }} />
        </Cell>
        <Cell label="narrow, a routine" width={NARROW}>
          <FormDemo start={{ ...emptyRoutineDraft('routine', NOW), title: 'Morning reading' }} />
        </Cell>
      </div>
    </div>
  );
}

// ---- Memory ------------------------------------------------------------------------------------------------------

type Kind = (typeof MEMORY_KINDS)[number]['id'];

const REAL_NOW = Date.now();

function note(over: Partial<MemoryNote<Kind>> & Pick<MemoryNote<Kind>, 'id' | 'kind' | 'text'>): MemoryNote<Kind> {
  return {
    quote: null,
    by: 'writer',
    createdAt: over.updatedAt ?? REAL_NOW - 2 * DAY,
    updatedAt: REAL_NOW - 2 * DAY,
    expiresAt: null,
    pinned: false,
    inPrompt: false,
    ...over,
  };
}

const NOTES: readonly MemoryNote<Kind>[] = [
  note({ id: 'rule', kind: 'rule', text: 'Never send a mail before 9 in the morning', by: 'person', inPrompt: true }),
  note({
    id: 'short',
    kind: 'preference',
    text: 'Likes short answers',
    quote: 'please keep it short',
    pinned: true,
    inPrompt: true,
  }),
  note({
    id: 'long',
    kind: 'fact',
    createdAt: REAL_NOW - 9 * DAY,
    text: `${LONG_TITLE}, and keeps the list at ${LONG_WORD}`,
    quote: 'I always look at the same four cards, the list is on that page, you can find it when you need it',
  }),
  note({
    id: 'oslo',
    kind: 'plan',
    text: 'Flight to Oslo',
    by: 'agent',
    updatedAt: REAL_NOW - DAY,
    expiresAt: REAL_NOW + 14 * DAY,
  }),
];

function MemoryDemo({
  notes: initial,
  loading,
}: {
  notes: readonly MemoryNote<Kind>[];
  loading?: boolean;
}): ReactElement {
  const [notes, setNotes] = useState(initial);
  const [view, setView] = useState<Kind | 'all'>('all');
  const [query, setQuery] = useState('');
  const [learn, setLearn] = useState(true);
  const [arrival, setArrival] = useState<MemoryArrival | null>(null);
  return (
    <div style={{ display: 'grid', gap: 12 }}>
      <Panel ariaLabel="Learning" padding="none">
        <MemoryLearn on={learn} onChange={setLearn} />
      </Panel>
      <Panel ariaLabel="Memory" padding="none">
        <MemoryToolbar kinds={MEMORY_KINDS} view={view} onViewChange={setView} query={query} onQueryChange={setQuery} />
        <MemoryAddRow
          kinds={MEMORY_KINDS}
          defaultKind="fact"
          onAdd={async (added) => {
            await soon();
            const id = `new-${notes.length}`;
            setNotes((now) => [note({ id, ...added, by: 'person', updatedAt: Date.now() }), ...now]);
            return id;
          }}
          onArrive={setArrival}
        />
        <MemoryGroups
          agent="Ada"
          notes={notes}
          kinds={MEMORY_KINDS}
          view={view}
          query={query}
          loading={loading}
          arrival={arrival}
          headingLevel={3}
          onEdit={async (id, edit) => {
            await soon();
            setNotes((now) => now.map((each) => (each.id === id ? { ...each, ...edit } : each)));
          }}
          onPin={(id, pinned) => setNotes((now) => now.map((each) => (each.id === id ? { ...each, pinned } : each)))}
          onDelete={(id) => setNotes((now) => now.filter((each) => each.id !== id))}
          onClearSearch={() => setQuery('')}
        />
      </Panel>
    </div>
  );
}

export function MemoryNotesSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <Cell label="notes of four kinds, one long">
        <MemoryDemo notes={NOTES} />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow" width={NARROW}>
          <MemoryDemo notes={NOTES} />
        </Cell>
        <Cell label="empty" width={NARROW}>
          <MemoryDemo notes={[]} />
        </Cell>
      </div>
      <Cell label="loading">
        <MemoryDemo notes={[]} loading />
      </Cell>
    </div>
  );
}

function change(over: Partial<MemoryChange> & Pick<MemoryChange, 'id' | 'op' | 'text'>): MemoryChange {
  return {
    noteId: `note-${over.id}`,
    at: REAL_NOW - DAY,
    by: 'writer',
    before: null,
    batch: null,
    undone: false,
    canUndo: over.undone !== true,
    ...over,
  };
}

const CHANGES: readonly MemoryChange[] = [
  change({ id: 1, op: 'add', text: 'Likes short answers' }),
  change({ id: 2, op: 'edit', by: 'person', text: 'Works from home on Mondays', before: 'Works from home on Fridays' }),
  change({ id: 3, op: 'merge', by: 'tidy', text: 'Flight to Oslo', batch: 'night' }),
  change({ id: 4, op: 'forget', by: 'tidy', text: 'Lives in Graz', batch: 'night' }),
  change({ id: 5, op: 'end', by: 'agent', text: 'Dentist on 14 December', canUndo: false }),
  change({ id: 6, op: 'add', by: 'agent', text: 'Has a cat', undone: true }),
  change({ id: 7, op: 'add', text: `${LONG_TITLE}, on ${LONG_WORD}` }),
];

function LearnedDemo({ changes: initial }: { changes: readonly MemoryChange[] }): ReactElement {
  const [changes, setChanges] = useState(initial);
  return (
    <Panel ariaLabel="Learned" padding="none">
      <MemoryLearned
        changes={changes}
        headingLevel={3}
        limit={6}
        onUndo={async ({ id }) => {
          await soon();
          setChanges((now) => now.map((each) => (each.id === id ? { ...each, undone: true } : each)));
        }}
        onUndoBatch={fails('The notes changed since.')}
        onOpen={nothing}
      />
    </Panel>
  );
}

function PillDemo({ text, op }: { text: string; op?: 'add' | 'forget' }): ReactElement {
  const [undone, setUndone] = useState(false);
  return (
    <MemoryPill
      text={text}
      op={op}
      fresh
      undone={undone}
      onUndo={async () => {
        await soon();
        setUndone(true);
      }}
      onOpen={nothing}
    />
  );
}

export function MemoryLearnedSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <div className="gallery-row" style={TOP}>
        <Cell label="saved from a message">
          <PillDemo text="Likes short answers" />
        </Cell>
        <Cell label="deleted">
          <PillDemo text="Lives in Graz" op="forget" />
        </Cell>
        <Cell label="taken back">
          <MemoryPill text="Lives in Graz" undone />
        </Cell>
        <Cell label="Undo fails">
          <MemoryPill text="Has a cat" onUndo={fails('')} />
        </Cell>
        <Cell label="long, narrow" width={NARROW}>
          <PillDemo text={LONG_TITLE} />
        </Cell>
      </div>
      <div className="gallery-row" style={TOP}>
        <Cell label="lately; the tidy cannot be undone" width={480}>
          <LearnedDemo changes={CHANGES} />
        </Cell>
        <Cell label="narrow" width={NARROW}>
          <LearnedDemo changes={CHANGES.slice(1)} />
        </Cell>
        <Cell label="nothing" width={NARROW}>
          <LearnedDemo changes={[]} />
        </Cell>
      </div>
    </div>
  );
}

const UNDO_KINDS = {
  note: { one: 'note', many: 'notes', done: 'deleted' },
  routine: { one: 'routine', many: 'routines', done: 'deleted' },
};

function UndoDemo({ kinds, onUndo }: { kinds: readonly ('note' | 'routine')[]; onUndo?: () => Promise<void> }) {
  const [entries, setEntries] = useState(() => kinds.map((kind, i) => ({ key: `${kind}-${i}`, kind })));
  const add = (): void => setEntries((now) => [...now, { key: `note-${Date.now()}`, kind: 'note' as const }]);
  return (
    <div style={{ position: 'relative', height: 120 }}>
      <Button size="sm" variant="secondary" onClick={add}>
        Delete a note
      </Button>
      <UndoToast
        placement="container"
        shortcut={false}
        duration={99_000}
        kinds={UNDO_KINDS}
        entries={entries}
        onUndo={onUndo ?? soon}
        onClose={(gone) => setEntries((now) => now.filter((entry) => !gone.includes(entry)))}
      />
    </div>
  );
}

export function UndoToastSection(): ReactElement {
  return (
    <div className="gallery-row" style={TOP}>
      <Cell label="one" width={400}>
        <UndoDemo kinds={['note']} />
      </Cell>
      <Cell label="several kinds" width={400}>
        <UndoDemo kinds={['note', 'note', 'routine']} />
      </Cell>
      <Cell label="narrow, Undo fails" width={NARROW}>
        <UndoDemo kinds={['routine', 'routine']} onUndo={fails('')} />
      </Cell>
      <Cell label="none" width={NARROW}>
        <UndoDemo kinds={[]} />
      </Cell>
    </div>
  );
}

// ---- Today and the thread ----------------------------------------------------------------------------------------

const SOURCES: readonly CardSource[] = [
  { title: 'Back at list price', url: 'https://www.shop.example/5090' },
  { title: 'Price history of the last ninety days', url: 'https://prices.example.org/history' },
  {
    title: 'A long title that needs more than the two lines a card has room for, so its end is cut with three dots',
    url: 'https://a-very-long-subdomain.of.another-domain.example.com/x',
  },
  { title: 'Note: wants a card under 2,000 euros', url: null },
  { title: 'Forum', url: 'https://forum.example/1' },
  { title: 'Review', url: 'https://review.example/r' },
];

export function SourceCardsSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <Cell label="six sources, three shown">
        <SourceCards sources={SOURCES} />
      </Cell>
      <Cell label="open">
        <SourceCards sources={SOURCES} defaultOpen />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow" width={NARROW}>
          <SourceCards sources={SOURCES} />
        </Cell>
        <Cell label="one card in a side panel" width={280}>
          <SourceCards sources={SOURCES} max={1} bare />
        </Cell>
        <Cell label="one source" width={280}>
          <SourceCards sources={SOURCES.slice(0, 1)} bare />
        </Cell>
        <Cell label="none: draws nothing">
          <SourceCards sources={[]} />
        </Cell>
      </div>
    </div>
  );
}

const BRIEF_AT = new Date(2026, 11, 22, 8, 2).getTime();

const POINTS = [
  { text: 'Answer the school. The form is filled in and waits for your OK.', when: 'By 17:00', onOpen: nothing },
  { text: 'The card is back at list price at one shop.', when: 'Until Friday' },
  { text: 'Two papers are ready to read.' },
];

const BRIEF_ACTIONS = (
  <>
    <Button size="sm" variant="ghost">
      Later
    </Button>
    <Button size="sm" variant="secondary">
      Done
    </Button>
  </>
);

export function CatchUpSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <Cell label="a brief with its report and sources">
        <CatchUp
          title="Brief"
          at={BRIEF_AT}
          lead="The school needs an answer about the trip today."
          points={POINTS}
          report={<p>The trip is on 14 January. The form asks for a phone number and for allergies.</p>}
          sources={SOURCES}
          actions={BRIEF_ACTIONS}
          fresh
        />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="side panel, long words, five points" width={NARROW}>
          <CatchUp
            title="Brief"
            at={BRIEF_AT}
            lead={`${LONG_TITLE}.`}
            points={[{ text: LONG_WORD, when: 'By 17:00', onOpen: nothing }, ...POINTS, { text: 'One more thing.' }]}
            report={<p>The long text.</p>}
            sources={SOURCES}
            maxSources={1}
            actions={BRIEF_ACTIONS}
          />
        </Cell>
        <Cell label="nothing today" width={NARROW}>
          <CatchUp title="Brief" at={BRIEF_AT} actions={BRIEF_ACTIONS} />
        </Cell>
        <Cell label="while it is written" width={NARROW}>
          <CatchUp title="Brief" at={null} making="Reading your notes" />
        </Cell>
      </div>
    </div>
  );
}

const STATUS: readonly { label: string; status: AgentStatusLine; action?: string }[] = [
  {
    label: 'running',
    status: {
      state: 'running',
      text: 'Checking GPU prices',
      step: 'Reading shop.example',
      startedAt: REAL_NOW - 72_000,
    },
  },
  { label: 'waiting', status: { state: 'waiting', text: 'The engine is off' }, action: 'Start engine' },
  { label: 'waiting, nothing to press', status: { state: 'waiting', text: 'Waits for power' } },
  { label: 'paused', status: { state: 'paused', text: 'Paused until 14:00' } },
  { label: 'problem', status: { state: 'problem', text: 'No model on this computer' }, action: 'Models' },
];

export function AgentStatusSection(): ReactElement {
  const [on, setOn] = useState(true);
  const long: AgentStatusLine = {
    state: 'running',
    text: LONG_TITLE,
    step: 'Reading',
    startedAt: REAL_NOW - 3_900_000,
  };
  return (
    <div className="gallery-stage">
      <Cell label="wide: the step beside the words">
        <AgentStatus label="Ada" status={STATUS[0]!.status} onStop={soon} />
      </Cell>
      <div className="gallery-row" style={TOP}>
        {STATUS.map(({ label, status, action }) => (
          <Cell key={label} label={label} width={420}>
            <AgentStatus
              label="Ada"
              status={status}
              onStop={soon}
              onResume={soon}
              onOpen={nothing}
              action={action === undefined ? undefined : { label: action, onAct: fails('The engine did not start.') }}
            />
          </Cell>
        ))}
        <Cell label="narrow, long words" width={NARROW}>
          <AgentStatus label="Ada" status={long} onStop={soon} />
        </Cell>
        <Cell label="narrow, a long problem" width={NARROW}>
          <AgentStatus
            label="Ada"
            status={{
              state: 'problem',
              text: 'The notes are open in another copy of the app, so nothing can be saved.',
            }}
            action={{ label: 'Try again', onAct: soon }}
          />
        </Cell>
        <Cell label="comes and goes" width={NARROW}>
          <div>
            <Button size="sm" variant="secondary" onClick={() => setOn(!on)}>
              {on ? 'Nothing to say' : 'Something to say'}
            </Button>
          </div>
          <AgentStatus label="Ada" status={on ? STATUS[0]!.status : null} onStop={soon} />
        </Cell>
      </div>
    </div>
  );
}

const PLAN: AgentPlanProps = {
  kind: 'monitor',
  title: 'Watch the GPU price',
  task: 'Open the page and compare the price with the last one.',
  when: 'Every hour',
  next: [NOW + 25 * MINUTE, NOW + 85 * MINUTE, NOW + 145 * MINUTE],
  target: 'https://shop.example/gpu',
  reads: 'web',
  tellWhen: 'when the price is under 900',
  stopWhen: '',
  state: 'waiting',
  onTurnOn: nothing,
  onChange: nothing,
  onNotNow: nothing,
};

function PlanDemo(): ReactElement {
  const [state, setState] = useState<AgentPlanProps['state']>('waiting');
  const [busy, setBusy] = useState<AgentPlanProps['busy']>(null);
  const answer = async (which: 'turn-on' | 'not-now'): Promise<void> => {
    setBusy(which);
    await soon();
    setBusy(null);
    setState(which === 'turn-on' ? 'on' : 'discarded');
  };
  return (
    <AgentPlan
      {...PLAN}
      state={state}
      busy={busy}
      onTurnOn={() => void answer('turn-on')}
      onNotNow={() => void answer('not-now')}
      onOpen={nothing}
      onUndo={() => setState('waiting')}
    />
  );
}

export function AgentPlanSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <Cell label="waits for an answer">
        <PlanDemo />
      </Cell>
      <Cell label="on">
        <AgentPlan {...PLAN} state="on" onOpen={nothing} />
      </Cell>
      <Cell label="not turned on">
        <AgentPlan {...PLAN} state="discarded" onUndo={nothing} />
      </Cell>
      <Cell label="a newer one took its place">
        <AgentPlan {...PLAN} state="replaced" />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow, long words, cannot work" width={NARROW}>
          <AgentPlan
            {...PLAN}
            title={LONG_TITLE}
            task={`${LONG_TITLE}. Start with ${LONG_WORD}.`}
            target={LONG_WORD}
            tellWhen="when one of the four prices went down by more than ten percent"
            stopWhen="when I bought one of them"
            problem="No search provider is set up, so this cannot look anything up."
          />
        </Cell>
        <Cell label="narrow, a plain reminder, the answer failed" width={NARROW}>
          <AgentPlan
            {...PLAN}
            kind="reminder"
            title="Call the school"
            task=""
            when="Once, today at 15:05"
            next={[NOW + 30 * MINUTE]}
            target={null}
            reads="nothing"
            tellWhen=""
            error="This was not saved. Try again."
          />
        </Cell>
      </div>
    </div>
  );
}

const LESS_ONE = [{ value: 'quieter', label: 'Put these in the brief' }];
const LESS_TWO = [...LESS_ONE, { value: 'off', label: 'Stop these' }];

function FeedbackDemo({ choices, broken = false }: { choices: typeof LESS_ONE; broken?: boolean }): ReactElement {
  const [state, setState] = useState<ResponseFeedbackState>(broken ? 'failed' : 'idle');
  return (
    <ResponseFeedback
      leading={
        <>
          <Button size="sm" variant="ghost">
            Done
          </Button>
          <Button size="sm" variant="ghost">
            Later
          </Button>
        </>
      }
      choices={choices}
      state={state}
      onSend={() => {
        setState('sending');
        void soon().then(() => setState(broken ? 'failed' : 'done'));
      }}
      outcome="These come with the brief from now on."
      doneLabel="Comes with the brief"
      onUndo={() => setState('idle')}
    />
  );
}

export function ResponseFeedbackSection(): ReactElement {
  return (
    <div className="gallery-row" style={TOP}>
      <Cell label="one answer" width={400}>
        <FeedbackDemo choices={LESS_ONE} />
      </Cell>
      <Cell label="several answers" width={400}>
        <FeedbackDemo choices={LESS_TWO} />
      </Cell>
      <Cell label="it did not arrive" width={400}>
        <FeedbackDemo choices={LESS_ONE} broken />
      </Cell>
      <Cell label="answered before" width={400}>
        <ResponseFeedback
          choices={LESS_ONE}
          state="done"
          onSend={nothing}
          outcome="These come with the brief from now on."
          doneLabel="Comes with the brief"
          onUndo={nothing}
        />
      </Cell>
      <Cell label="narrow, long words" width={NARROW}>
        <ResponseFeedback
          choices={[
            ...LESS_TWO,
            { value: 'long', label: 'Only tell me when a price goes down by more than ten percent' },
          ]}
          state="idle"
          onSend={nothing}
          outcome="You hear of it only when a price goes down by more than ten percent."
          doneLabel="Only when a price goes down by more than ten percent"
        />
      </Cell>
    </div>
  );
}

const icon = { size: 14, strokeWidth: 1.75, 'aria-hidden': true } as const;
const GROUPS = [
  { id: 'remind', label: 'Remind', icon: <Bell {...icon} /> },
  { id: 'watch', label: 'Watch', icon: <Eye {...icon} /> },
  { id: 'plan', label: 'Plan', icon: <ListTodo {...icon} /> },
];
const STARTERS: readonly StarterPrompt[] = [
  {
    id: 'friday',
    group: 'remind',
    title: 'Remind me on Friday',
    description: 'Once, at the time you say',
    prompt: 'Remind me on Friday at 17:00 to ',
  },
  { id: 'daily', group: 'remind', title: 'Remind me every evening', prompt: 'Remind me every evening to ' },
  {
    id: 'page',
    group: 'watch',
    title: 'Watch a page',
    description: 'Tells you when it changes',
    prompt: 'Tell me when this page changes: ',
  },
  { id: 'folder', group: 'watch', title: 'Watch a folder', prompt: 'Tell me when a file arrives in ' },
  { id: 'week', group: 'plan', title: 'Plan my week', prompt: 'Help me plan this week.' },
  {
    id: 'long',
    group: 'plan',
    title: LONG_TITLE,
    description: 'Reads the four pages each morning and writes down what changed since the day before',
    prompt: `${LONG_TITLE}.`,
  },
];

export function StarterPromptsSection(): ReactElement {
  const [picked, setPicked] = useState<string | null>(null);
  const shared = {
    title: 'Hello, I am Ada',
    description: 'I remember, watch and remind. Pick one or write your own.',
    groups: GROUPS,
    pickedId: picked,
    onPick: ({ id }: StarterPrompt) => setPicked(id),
  };
  return (
    <div className="gallery-stage">
      <Cell label="four of six">
        <StarterPrompts {...shared} prompts={STARTERS} />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow" width={NARROW}>
          <StarterPrompts {...shared} prompts={[STARTERS[5]!, ...STARTERS.slice(0, 5)]} />
        </Cell>
        <Cell label="no prompts" width={NARROW}>
          <StarterPrompts {...shared} prompts={[]} />
        </Cell>
      </div>
    </div>
  );
}

const ANSWERS: OnboardingAnswers = {
  userName: '',
  language: null,
  wants: ['remind', 'brief'],
  style: 'short',
  brief: { on: true, time: '08:00' },
  quiet: { on: true, from: '22:00', to: '07:00' },
  learn: true,
};
const LANGUAGES = [
  { value: 'de', label: 'Deutsch' },
  { value: 'en-GB', label: 'English' },
];

export function OnboardingSurveySection(): ReactElement {
  const shared = { defaults: ANSWERS, notesPlace: '~/.portato/personal', onFinish: nothing };
  return (
    <div className="gallery-stage">
      <Cell label="all questions, with a language">
        <OnboardingSurvey {...shared} languages={LANGUAGES} />
      </Cell>
      <Cell label="what can I help with">
        <OnboardingSurvey {...shared} steps={['wants', 'consent']} />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow, writing" width={NARROW}>
          <OnboardingSurvey {...shared} steps={['style', 'consent']} />
        </Cell>
        <Cell label="narrow, times" width={NARROW}>
          <OnboardingSurvey {...shared} steps={['times', 'consent']} />
        </Cell>
        <Cell label="narrow, consent, a long folder, the answers did not arrive" width={NARROW}>
          <OnboardingSurvey
            {...shared}
            steps={['consent']}
            notesPlace="/Users/someone-with-a-long-name/Library/Application Support/Portato/personal"
            error="This was not saved. Try again."
          />
        </Cell>
        <Cell label="narrow, on their way" width={NARROW}>
          <OnboardingSurvey {...shared} steps={['consent']} busy />
        </Cell>
      </div>
    </div>
  );
}

const PREFERENCES: NotificationPreferencesValue = {
  quiet: { on: true, from: '22:00', to: '07:00' },
  perDay: 8,
  showWords: false,
};
const NOTIFICATION = {
  app: 'Portato',
  mark: <Bell size={20} strokeWidth={1.75} aria-hidden="true" />,
  title: 'Ada',
  text: 'The price went from 949 to 899.',
  fixed: 'Something for you',
};

function PreferencesDemo({ save, long = false }: { save?: 'failed'; long?: boolean }): ReactElement {
  const [value, setValue] = useState(PREFERENCES);
  const [state, setState] = useState<NotificationPreferencesSave>(save ?? 'idle');
  return (
    <NotificationPreferences
      value={value}
      onChange={(patch) => {
        setValue((now) => ({ ...now, ...patch }));
        setState('saving');
        void soon().then(() => setState(save ?? 'saved'));
      }}
      save={state}
      onRetry={() => setState('saving')}
      preview={long ? { ...NOTIFICATION, text: `${LONG_TITLE}. ${LONG_WORD}` } : NOTIFICATION}
    />
  );
}

export function NotificationPreferencesSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <Cell label="quiet hours on">
        <PreferencesDemo />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow, not saved; long words once they show" width={NARROW}>
          <PreferencesDemo save="failed" long />
        </Cell>
        <Cell label="two rows, not known yet" width={NARROW}>
          <NotificationPreferences value={null} onChange={nothing} />
        </Cell>
      </div>
    </div>
  );
}

// ---- Activity ----------------------------------------------------------------------------------------------------

function feedRun(over: Partial<FeedRun> = {}): FeedRun {
  return {
    id: 'run',
    jobId: 'job',
    kind: 'monitor',
    cause: 'time',
    state: 'done',
    startedAt: NOW - HOUR,
    endedAt: NOW - HOUR + 42_000,
    result: 'told',
    why: 'The price went from 949 to 899.',
    messageId: 'message',
    sessionId: 'session',
    model: 'Qwen3.6-35B-A3B-4bit',
    tokens: 12_840,
    sources: SOURCES,
    ...over,
  };
}

function feedChange(over: Partial<FeedChange> & Pick<FeedChange, 'id' | 'op' | 'text'>): FeedChange {
  return { by: 'writer', before: null, batch: null, undone: false, canUndo: true, ...over };
}

function feedItem(over: Partial<FeedItem> & Pick<FeedItem, 'id' | 'at' | 'type' | 'title'>): FeedItem {
  return { detail: '', run: null, change: null, looks: null, ...over };
}

const FEED: readonly FeedItem[] = [
  feedItem({
    id: 'live',
    at: NOW - MINUTE,
    type: 'run',
    title: 'Tickets for Friday',
    run: feedRun({ id: 'live', state: 'running', endedAt: null, result: null, why: '', sources: [], messageId: null }),
  }),
  feedItem({ id: 'told', at: NOW - HOUR, type: 'run', title: 'GPU prices', run: feedRun({ id: 'told' }) }),
  feedItem({
    id: 'quiet',
    at: NOW - 6 * HOUR,
    type: 'run',
    title: 'Morning reading',
    run: feedRun({ id: 'quiet', kind: 'routine', result: 'quiet', why: 'Nothing new since yesterday.', sources: [] }),
  }),
  feedItem({
    id: 'edit',
    at: NOW - 7 * HOUR,
    type: 'note',
    title: 'Works from home on Mondays',
    change: feedChange({
      id: 1,
      op: 'edit',
      text: 'Works from home on Mondays',
      before: 'Works from home on Fridays',
    }),
  }),
  feedItem({
    id: 'looks',
    at: NOW - 8 * HOUR,
    type: 'looks',
    title: 'Tickets for Friday',
    looks: { jobId: 'job', count: 24 },
  }),
  feedItem({
    id: 'failed',
    at: NOW - 30 * HOUR,
    type: 'run',
    title: LONG_TITLE,
    run: feedRun({
      id: 'failed',
      kind: 'routine',
      state: 'failed',
      result: 'failed',
      why: `Three pages did not answer, among them ${LONG_WORD}. It tries again at the next time.`,
      sources: [],
      messageId: null,
    }),
  }),
  feedItem({
    id: 'tidy',
    at: NOW - 35 * HOUR,
    type: 'note',
    title: 'Flight to Oslo',
    change: feedChange({ id: 2, op: 'merge', by: 'tidy', text: 'Flight to Oslo', batch: 'night' }),
  }),
  feedItem({ id: 'event', at: NOW - 36 * HOUR, type: 'event', title: 'Paused until 14:00' }),
];

function FeedDemo({
  start = 'all',
  ...rest
}: { start?: FeedFilter } & Pick<ActivityFeedProps, 'items' | 'counts' | 'loading' | 'hasMore'>): ReactElement {
  const [filter, setFilter] = useState(start);
  return (
    <ActivityFeed
      {...rest}
      now={NOW}
      filter={filter}
      onFilterChange={setFilter}
      onMore={nothing}
      onUndo={soon}
      onUndoBatch={fails('The notes changed since')}
      renderSteps={() => <p>Read two pages, then wrote one message.</p>}
      onOpenMessage={nothing}
      onOpenJob={nothing}
    />
  );
}

export function ActivityFeedSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <Cell label="two days, with older ones to load">
        <FeedDemo items={FEED} counts={{ all: 8, failed: 1 }} hasMore />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="narrow" width={NARROW}>
          <FeedDemo items={FEED} />
        </Cell>
        <Cell label="nothing failed" width={NARROW}>
          <FeedDemo items={[]} start="failed" />
        </Cell>
      </div>
      <Cell label="loading">
        <FeedDemo items={[]} loading />
      </Cell>
    </div>
  );
}

// ---- Free Arc items of the forms ---------------------------------------------------------------------------------

const TOPICS = ['Mail', 'Calendar', 'Files', 'Web', 'Messages'].map((label) => ({ value: label, label }));

export function FormPartsSection(): ReactElement {
  const [topics, setTopics] = useState(['Mail']);
  return (
    <div className="gallery-stage">
      <div className="gallery-row" style={TOP}>
        <Cell label="TimePicker" width={200}>
          <TimePicker label="Start" defaultValue="08:00" minuteStep={5} format="24h" />
        </Cell>
        <Cell label="disabled" width={200}>
          <TimePicker label="End" defaultValue="18:00" format="24h" disabled />
        </Cell>
        <Cell label="no value given" width={200}>
          <TimePicker label="At" format="24h" />
        </Cell>
      </div>
      <div className="gallery-row" style={TOP}>
        <Cell label="ToggleGroup, several">
          <ToggleGroup type="multiple" label="Days" size="sm" defaultValue={['mon', 'wed']}>
            <ToggleGroup.Item value="mon" label="Monday">
              Mon
            </ToggleGroup.Item>
            <ToggleGroup.Item value="tue" label="Tuesday">
              Tue
            </ToggleGroup.Item>
            <ToggleGroup.Item value="wed" label="Wednesday">
              Wed
            </ToggleGroup.Item>
          </ToggleGroup>
        </Cell>
        <Cell label="one">
          <ToggleGroup label="Size" defaultValue="m">
            <ToggleGroup.Item value="s">Small</ToggleGroup.Item>
            <ToggleGroup.Item value="m">Medium</ToggleGroup.Item>
            <ToggleGroup.Item value="l">Large</ToggleGroup.Item>
          </ToggleGroup>
        </Cell>
      </div>
      <Cell label="ChipGroup, the rest folds">
        <ChipGroup label="Topics" options={TOPICS} value={topics} onValueChange={setTopics} maxVisible={3} />
      </Cell>
      <div className="gallery-row" style={TOP}>
        <Cell label="Textarea" width={400}>
          <Textarea label="What to do" description="0 of 4,000 characters" rows={4} />
        </Cell>
        <Cell label="with an error" width={400}>
          <Textarea label="What to do" error="Write what to do" defaultValue="" />
        </Cell>
        <Cell label="long, narrow" width={NARROW}>
          <Textarea label="What to do" defaultValue={`${LONG_TITLE}. ${LONG_WORD}`} />
        </Cell>
      </div>
      <Cell label="StatusDot">
        <div className="gallery-row">
          <StatusDot status="online" />
          <StatusDot status="busy" />
          <StatusDot status="away" />
          <StatusDot status="degraded" />
          <StatusDot status="offline" />
          <StatusDot status="running" label="Works on GPU prices" tone="info" pulse />
        </div>
      </Cell>
    </div>
  );
}
