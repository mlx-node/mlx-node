// Adapted from the Arc Pro component activity-feed (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import {
  AlarmClock,
  ArrowUp,
  BrushCleaning,
  CalendarCheck,
  Check,
  ChevronDown,
  Clock,
  Combine,
  Eye,
  Hourglass,
  Info,
  ListTodo,
  LoaderCircle,
  MessageSquare,
  Minus,
  NotebookPen,
  Pencil,
  Plus,
  Repeat,
  Square,
  Sunrise,
  Undo2,
  X,
  type LucideIcon,
} from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useCallback, useEffect, useId, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import { errMessage } from '../../../lib/errors';
import {
  formatClock,
  formatCount,
  formatCountNoun,
  formatDay,
  formatDuration,
} from '../../../lib/format';
import { parseModelDisplay } from '../../../lib/model-display';
import { dayWords } from '../../../lib/personal/moment-words';
import { Button } from '../../arc/button/button';
import SegmentedControl from '../../arc/segmented-control/segmented-control';
import { Disclosure } from '../disclosure/disclosure';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { SourceCards, type CardSource } from '../source-cards/source-cards';
import { SwapText } from '../swap-text/swap-text';
import styles from './activity-feed.module.css';

export type FeedRunKind = 'routine' | 'monitor' | 'reminder' | 'task' | 'brief' | 'tidy';
export type FeedRunResult = 'told' | 'brief' | 'quiet' | 'failed' | 'cancelled' | 'missed';

export interface FeedRun {
  id: string;
  jobId: string | null;
  kind: FeedRunKind;
  /** `late`: the time had passed before it could start. `change`: something new was seen. */
  cause: 'time' | 'late' | 'change' | 'person';
  state: 'waiting' | 'running' | 'done' | 'failed' | 'cancelled';
  startedAt: number | null;
  endedAt: number | null;
  result: FeedRunResult | null;
  /** One sentence: why it told, stayed quiet or failed. */
  why: string;
  messageId: string | null;
  /** Null when no model ran or its files are gone: the row has no steps then. */
  sessionId: string | null;
  model: string | null;
  tokens: number | null;
  sources: readonly CardSource[];
}

export interface FeedChange {
  id: number;
  by: 'person' | 'agent' | 'writer' | 'tidy';
  op: 'add' | 'edit' | 'forget' | 'restore' | 'merge' | 'end';
  /** Empty once a removed note is gone for good: there is nothing to undo then. */
  text: string;
  /** The text before an edit. */
  before: string | null;
  /** Changes made in one go share a batch and can be undone together. */
  batch: string | null;
  undone: boolean;
  /** An undo would work now. Without it the row offers none. */
  canUndo?: boolean;
}

export interface FeedItem {
  id: string;
  /** Epoch ms. */
  at: number;
  /** `looks`: the checks of one monitor on one day that saw no change. */
  type: 'run' | 'note' | 'looks' | 'event';
  title: string;
  /** The reason in one sentence. A run without one shows its `why`. */
  detail: string;
  run: FeedRun | null;
  change: FeedChange | null;
  looks: { jobId: string; count: number } | null;
}

export type FeedFilter = 'all' | 'told' | 'quiet' | 'failed' | 'memory';

export interface ActivityFeedProps {
  /** Newest first, already filtered. */
  items: readonly FeedItem[];
  filter: FeedFilter;
  onFilterChange: (filter: FeedFilter) => void;
  /** Numbers beside the filter names, where they are known. */
  counts?: Partial<Record<FeedFilter, number>>;
  /** The first page of this filter is on its way. */
  loading?: boolean;
  /** The list did not load: over the entries from before, or in the place of an empty list. */
  problem?: ReactNode;
  /** There are older entries: shows "Show earlier". */
  hasMore?: boolean;
  onMore?: () => void;
  loadingMore?: boolean;
  /** Takes one change of a note back. The row shows the message of a rejection. */
  onUndo?: (change: FeedChange) => Promise<unknown>;
  /** Takes back all changes of one batch. */
  onUndoBatch?: (batch: string) => Promise<unknown>;
  /** What a run did, step by step. Called when "What it did" opens the first time. */
  renderSteps?: (run: FeedRun) => ReactNode;
  /** The page shows what a run did in a place of its own: "What it did" is a button then. */
  onOpenSteps?: (run: FeedRun) => void;
  onOpenMessage?: (messageId: string) => void;
  onOpenJob?: (jobId: string) => void;
  /** The day "Today" stands for, epoch ms. Default: the clock. */
  now?: number;
  className?: string;
}

type Tone = 'muted' | 'accent' | 'success' | 'warning' | 'danger';

interface Sign {
  words: string;
  icon: LucideIcon;
  tone: Tone;
}

const FILTERS: readonly { value: FeedFilter; label: string; empty: string }[] = [
  { value: 'all', label: 'All', empty: 'Nothing has happened yet.' },
  { value: 'told', label: 'Told you', empty: 'No messages yet.' },
  { value: 'quiet', label: 'Quiet', empty: 'No quiet checks yet.' },
  { value: 'failed', label: 'Failed', empty: 'Nothing failed.' },
  { value: 'memory', label: 'Memory', empty: 'No changes to your notes yet.' },
];

const KINDS: Record<FeedRunKind, { words: string; icon: LucideIcon }> = {
  routine: { words: 'Routine', icon: Repeat },
  monitor: { words: 'Monitor', icon: Eye },
  reminder: { words: 'Reminder', icon: AlarmClock },
  task: { words: 'Task', icon: ListTodo },
  brief: { words: 'Brief', icon: Sunrise },
  tidy: { words: 'Tidy', icon: BrushCleaning },
};

const RESULTS: Record<FeedRunResult, Sign> = {
  told: { words: 'Told you', icon: MessageSquare, tone: 'accent' },
  brief: { words: 'Kept for the brief', icon: Sunrise, tone: 'muted' },
  quiet: { words: 'Quiet', icon: Minus, tone: 'muted' },
  failed: { words: 'Failed', icon: X, tone: 'danger' },
  cancelled: { words: 'Stopped', icon: Square, tone: 'muted' },
  missed: { words: 'Missed', icon: Clock, tone: 'warning' },
};

const RUNNING: Sign = { words: 'Running', icon: LoaderCircle, tone: 'accent' };
const WAITING: Sign = { words: 'Waiting', icon: Hourglass, tone: 'muted' };
const DONE: Sign = { words: 'Done', icon: Check, tone: 'success' };

const CAUSES: Record<FeedRun['cause'], string> = {
  time: 'It was time',
  late: 'Later than planned',
  change: 'Something changed',
  person: 'You started it',
};

const AUTHORS: Record<FeedChange['by'], string> = {
  person: 'By you',
  agent: 'In the conversation',
  writer: 'From your messages',
  tidy: 'Nightly tidy',
};

const OPS: Record<FeedChange['op'], Sign> = {
  add: { words: 'Added', icon: Plus, tone: 'success' },
  edit: { words: 'Changed', icon: Pencil, tone: 'muted' },
  forget: { words: 'Removed', icon: Minus, tone: 'danger' },
  restore: { words: 'Restored', icon: Undo2, tone: 'muted' },
  merge: { words: 'Merged', icon: Combine, tone: 'muted' },
  end: { words: 'Ended', icon: CalendarCheck, tone: 'muted' },
};

const INSTANT = { duration: 0 } as const;
const NONE: ReadonlySet<string> = new Set();
const SKELETON_ROWS = 5;
const STEPS = 'What it did';

function signOfRun(run: FeedRun): Sign {
  if (run.state === 'running') return RUNNING;
  if (run.state === 'waiting') return WAITING;
  if (run.result !== null) return RESULTS[run.result];
  if (run.state === 'failed') return RESULTS.failed;
  if (run.state === 'cancelled') return RESULTS.cancelled;
  return DONE;
}

function dayStart(ms: number): number {
  const day = new Date(ms);
  day.setHours(0, 0, 0, 0);
  return day.getTime();
}

/** "Friday" with its date beside it; an older day is its date. */
function dayTitle(day: number, now: number): { title: string; date: string | null } {
  const words = dayWords(Math.min(day, now), now);
  const title = words.charAt(0).toUpperCase() + words.slice(1);
  const date = formatDay(day);
  return { title, date: words.includes(date) ? null : date };
}

function groupByDay(items: readonly FeedItem[]): { day: number; items: FeedItem[] }[] {
  const groups: { day: number; items: FeedItem[] }[] = [];
  for (const item of items) {
    const day = dayStart(item.at);
    const last = groups[groups.length - 1];
    if (last !== undefined && last.day === day) last.items.push(item);
    else groups.push({ day, items: [item] });
  }
  return groups;
}

/** A button that stays in its place when it is done, so the focus does not fall to the page. */
function UndoButton({
  label,
  doneLabel,
  name,
  undone,
  onUndo,
  onError,
}: {
  label: string;
  doneLabel: string;
  /** What it takes back, for a screen reader: there are many on one page. */
  name?: string;
  undone: boolean;
  onUndo: () => Promise<unknown>;
  onError: (text: string | null) => void;
}): ReactElement {
  const [state, setState] = useState<'rest' | 'busy' | 'done'>('rest');
  const [undoneBefore] = useState(undone);
  const isDone = undone || state === 'done';
  if (undoneBefore) return <span className={styles.undone}>{doneLabel}</span>;
  const press = (): void => {
    onError(null);
    setState('busy');
    onUndo().then(
      () => setState('done'),
      (error: unknown) => {
        setState('rest');
        onError(errMessage(error));
      },
    );
  };
  return (
    <Button
      type="button"
      size="sm"
      variant="secondary"
      className={cn(styles.undo, isDone && styles.undoDone)}
      loading={state === 'busy' && !isDone}
      aria-disabled={isDone || undefined}
      aria-label={name === undefined ? undefined : `${isDone ? doneLabel : label}: ${name}`}
      onClick={isDone ? undefined : press}
    >
      {isDone ? doneLabel : label}
    </Button>
  );
}

/** The text before and after, as two lines of a diff. */
function NoteDiff({ before, after }: { before: string; after: string }): ReactElement {
  return (
    <div className={styles.diff}>
      <p className={styles.diffLine} data-kind="remove">
        <span aria-hidden="true">−</span>
        <span>
          <span className={styles.srOnly}>Before: </span>
          {before}
        </span>
      </p>
      <p className={styles.diffLine} data-kind="add">
        <span aria-hidden="true">+</span>
        <span>
          <span className={styles.srOnly}>After: </span>
          {after}
        </span>
      </p>
    </div>
  );
}

function RunDetail({ run, feed }: { run: FeedRun; feed: ActivityFeedProps }): ReactElement {
  const { renderSteps, onOpenSteps, onOpenMessage, onOpenJob } = feed;
  const { messageId, jobId } = run;
  const took = run.startedAt !== null && run.endedAt !== null ? run.endedAt - run.startedAt : null;
  const facts: { name: string; value: string; title?: string }[] = [{ name: 'Why it ran', value: CAUSES[run.cause] }];
  if (took !== null) facts.push({ name: 'Took', value: formatDuration(took) });
  if (run.model !== null) facts.push({ name: 'Model', value: parseModelDisplay(run.model).name, title: run.model });
  if (run.tokens !== null) facts.push({ name: 'Tokens', value: formatCount(run.tokens) });
  const canOpenMessage = messageId !== null && onOpenMessage !== undefined;
  const canOpenJob = jobId !== null && onOpenJob !== undefined;
  const canOpenSteps = run.sessionId !== null && onOpenSteps !== undefined;
  return (
    <>
      <dl className={styles.facts}>
        {facts.map((fact) => (
          <div key={fact.name}>
            <dt>{fact.name}</dt>
            <dd title={fact.title}>{fact.value}</dd>
          </div>
        ))}
      </dl>
      {run.sources.length > 0 ? <SourceCards sources={run.sources} /> : null}
      {renderSteps !== undefined && run.sessionId !== null ? <Steps run={run} render={renderSteps} /> : null}
      {canOpenMessage || canOpenJob || canOpenSteps ? (
        <div className={styles.links}>
          {canOpenSteps ? (
            <Button type="button" size="sm" variant="secondary" onClick={() => onOpenSteps(run)}>
              {STEPS}
            </Button>
          ) : null}
          {canOpenMessage ? (
            <Button type="button" size="sm" variant="secondary" onClick={() => onOpenMessage(messageId)}>
              Show the message
            </Button>
          ) : null}
          {canOpenJob ? (
            <Button type="button" size="sm" variant="ghost" onClick={() => onOpenJob(jobId)}>
              {`Show the ${KINDS[run.kind].words.toLowerCase()}`}
            </Button>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

function Steps({ run, render }: { run: FeedRun; render: (run: FeedRun) => ReactNode }): ReactElement {
  const [open, setOpen] = useState(false);
  const [wasOpen, setWasOpen] = useState(false);
  const change = (next: boolean): void => {
    setOpen(next);
    if (next) setWasOpen(true);
  };
  return (
    <Disclosure className={styles.steps} title={STEPS} open={open} onOpenChange={change}>
      {wasOpen ? render(run) : null}
    </Disclosure>
  );
}

/** The batch of a change, when its Undo can take back this one or a neighbour of it. */
function batchToUndo(change: FeedChange | null, items: readonly FeedItem[]): string | null {
  if (change === null || change.batch === null) return null;
  const { batch, undone } = change;
  return undone || items.some((item) => item.change?.batch === batch && item.change.canUndo === true) ? batch : null;
}

function Row({
  item,
  feed,
  open,
  arrives,
  still,
  onToggle,
}: {
  item: FeedItem;
  feed: ActivityFeedProps;
  open: boolean;
  arrives: boolean;
  still: boolean;
  onToggle: (id: string) => void;
}): ReactElement {
  const detailId = useId();
  const [error, setError] = useState<string | null>(null);
  const { run, change, looks } = item;

  let Icon: LucideIcon = Info;
  let sign: Sign | null = null;
  let words: string[] = [];
  if (run !== null) {
    Icon = KINDS[run.kind].icon;
    sign = signOfRun(run);
    words = [KINDS[run.kind].words, sign.words];
  } else if (change !== null) {
    Icon = change.by === 'tidy' ? BrushCleaning : NotebookPen;
    sign = OPS[change.op];
    words = [sign.words, AUTHORS[change.by]];
  } else if (looks !== null) {
    Icon = KINDS.monitor.icon;
    sign = RESULTS.quiet;
    words = [KINDS.monitor.words, sign.words];
  }
  let reason = item.detail.trim() || (run?.why.trim() ?? '');
  if (reason === '' && looks !== null) reason = `Looked ${formatCountNoun(looks.count, 'time', 'times')}, nothing new.`;

  const before = change !== null && change.before !== null && change.before !== change.text ? change.before : null;
  const batch = feed.onUndoBatch === undefined ? null : batchToUndo(change, feed.items);
  let detail: ReactNode = null;
  if (run !== null) detail = <RunDetail run={run} feed={feed} />;
  else if (change !== null && (before !== null || batch !== null))
    detail = (
      <>
        {before === null ? null : <NoteDiff before={before} after={change.text} />}
        {batch === null || feed.onUndoBatch === undefined ? null : (
          <div className={styles.links}>
            <UndoButton
              label="Undo all of this tidy"
              doneLabel="All undone"
              undone={change.undone}
              onUndo={() => feed.onUndoBatch!(batch)}
              onError={setError}
            />
          </div>
        )}
      </>
    );
  else if (looks !== null && feed.onOpenJob !== undefined)
    detail = (
      <div className={styles.links}>
        <Button type="button" size="sm" variant="secondary" onClick={() => feed.onOpenJob!(looks.jobId)}>
          Show the monitor
        </Button>
      </div>
    );
  const canUndo = change !== null && feed.onUndo !== undefined && (change.undone || change.canUndo === true);
  const isOpen = open && detail !== null;

  // A newer change of the note takes the Undo away, also under the finger: the focus stays in the row.
  const body = useRef<HTMLDivElement>(null);
  const undoHadFocus = useRef(false);
  useEffect(() => {
    if (canUndo || !undoHadFocus.current) return;
    undoHadFocus.current = false;
    body.current?.focus({ preventScroll: true });
  }, [canUndo]);

  const head = (
    <>
      <span className={styles.headText}>
        <span className={styles.sentence}>
          <strong>{item.title}</strong>
          {words.length === 0 ? null : (
            <>
              {' '}
              <span className={styles.words}>{words.join(' · ')}</span>
            </>
          )}
        </span>
        {reason === '' ? null : (
          <>
            <span className={styles.srOnly}>. </span>
            <span className={styles.reason} data-tone={sign?.tone === 'danger' && run !== null ? 'danger' : undefined}>
              {reason}
            </span>
          </>
        )}
      </span>
      <span className={styles.side}>
        <time className={styles.time} dateTime={new Date(item.at).toISOString()}>
          {formatClock(item.at)}
        </time>
        {detail === null ? null : (
          <ChevronDown className={styles.chevron} size={14} strokeWidth={1.75} aria-hidden="true" />
        )}
      </span>
    </>
  );

  return (
    <motion.li
      className={styles.item}
      data-id={item.id}
      initial={arrives && !still ? { height: 0, opacity: 0 } : false}
      animate={{ height: 'auto', opacity: 1 }}
      transition={{ height: motionX.spring.expand, opacity: { duration: motionX.reveal.duration } }}
    >
      <div className={styles.row}>
        <span className={styles.mark} aria-hidden="true">
          <Icon size={16} strokeWidth={1.75} />
          {sign === null ? null : (
            <span className={styles.badge} data-tone={sign.tone} data-spin={sign === RUNNING ? '' : undefined}>
              <sign.icon size={10} strokeWidth={2.25} />
            </span>
          )}
        </span>
        <div ref={body} className={styles.body} tabIndex={-1}>
          <div className={styles.top}>
            {detail === null ? (
              <div className={styles.head}>{head}</div>
            ) : (
              <button
                type="button"
                className={styles.head}
                aria-expanded={isOpen}
                aria-controls={detailId}
                onClick={() => onToggle(item.id)}
              >
                {head}
              </button>
            )}
            {canUndo ? (
              <span
                className={styles.action}
                onFocus={() => {
                  undoHadFocus.current = true;
                }}
                onBlur={() => {
                  undoHadFocus.current = false;
                }}
              >
                <UndoButton
                  label="Undo"
                  doneLabel="Undone"
                  name={change.text}
                  undone={change.undone}
                  onUndo={() => feed.onUndo!(change)}
                  onError={setError}
                />
              </span>
            ) : null}
          </div>
          {error === null ? null : (
            <p className={styles.error} role="alert">
              {error}
            </p>
          )}
          {detail === null ? null : (
            <div id={detailId}>
              <AnimatePresence initial={false}>
                {isOpen ? (
                  <motion.div
                    key="detail"
                    className={styles.detailWrap}
                    initial={still ? false : { height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={
                      still
                        ? INSTANT
                        : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } }
                    }
                  >
                    <div className={styles.detail}>{detail}</div>
                  </motion.div>
                ) : null}
              </AnimatePresence>
            </div>
          )}
        </div>
      </div>
    </motion.li>
  );
}

function Skeleton(): ReactElement {
  return (
    <div className={styles.items} aria-hidden="true">
      {Array.from({ length: SKELETON_ROWS }, (_, index) => (
        <div key={index} className={cn(styles.row, styles.bone)}>
          <span className={styles.boneMark} />
          <span className={styles.boneText}>
            <span className={styles.bar} />
            <span className={cn(styles.bar, styles.barLong)} />
          </span>
        </div>
      ))}
    </div>
  );
}

/** The ids on screen for one filter. An entry that is newer than these waits behind the pill. */
interface Shown {
  filter: FeedFilter;
  ids: ReadonlySet<string>;
}

/** Which entries are new: not on screen yet, and above one that is. Older pages come below, so they show at once. */
function splitNew(
  items: readonly FeedItem[],
  ids: ReadonlySet<string>,
): { held: FeedItem[]; shown: readonly FeedItem[] } {
  let last = -1;
  items.forEach((item, index) => {
    if (ids.has(item.id)) last = index;
  });
  const isNew = (item: FeedItem, index: number): boolean => index < last && !ids.has(item.id);
  const held = items.filter(isNew);
  return held.length === 0 ? { held, shown: items } : { held, shown: items.filter((item, i) => !isNew(item, i)) };
}

/**
 * What the agent did, by day, newest first: runs, changes of notes and events, each with its reason. A row opens to
 * what it was made from. Entries that arrive while the page is open wait behind a pill, so the list never moves under
 * a reader.
 */
export function ActivityFeed(props: ActivityFeedProps): ReactElement {
  const {
    items,
    filter,
    onFilterChange,
    counts,
    loading = false,
    hasMore = false,
    onMore,
    loadingMore = false,
  } = props;
  const still = useStaticMotion();
  const headingId = useId();
  const root = useRef<HTMLDivElement>(null);
  const [opened, setOpened] = useState<ReadonlySet<string>>(NONE);
  const [seen, setSeen] = useState<Shown>({ filter, ids: NONE });
  const [arrived, setArrived] = useState<ReadonlySet<string>>(NONE);
  const [spoken, setSpoken] = useState('');
  const [paged, setPaged] = useState(false);
  const focusId = useRef<string | null>(null);
  const end = useRef<HTMLParagraphElement>(null);
  const moreHadFocus = useRef(false);

  const ids = seen.filter === filter ? seen.ids : NONE;
  const { held, shown } = splitNew(items, ids);
  // What the user did here, such as an Undo, waits with the rest but is no news.
  const news = held.filter((item) => item.change?.by !== 'person').length;
  if (loading) {
    if (ids.size > 0 || seen.filter !== filter) setSeen({ filter, ids: NONE });
  } else if (seen.filter !== filter || shown.some((item) => !ids.has(item.id)))
    setSeen({ filter, ids: new Set(shown.map((item) => item.id)) });

  const toggle = useCallback((id: string): void => {
    setOpened((before) => {
      const next = new Set(before);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  }, []);

  const reveal = (): void => {
    setArrived(new Set(held.map((item) => item.id)));
    setSeen({ filter, ids: new Set(items.map((item) => item.id)) });
    setSpoken(`${formatCountNoun(news, 'new entry', 'new entries')} shown`);
    focusId.current = held[0]?.id ?? null;
  };

  // The pill had the focus and is gone: the first new entry takes it.
  useEffect(() => {
    const id = focusId.current;
    if (id === null) return;
    focusId.current = null;
    const rows = [...(root.current?.querySelectorAll<HTMLElement>('[data-id]') ?? [])];
    const row = rows.find((node) => node.dataset.id === id);
    const target = row?.querySelector<HTMLElement>('button') ?? row;
    if (target === undefined) return;
    if (target === row) target.tabIndex = -1;
    target.focus({ preventScroll: true });
  }, [seen]);

  useEffect(() => {
    if (hasMore || !moreHadFocus.current) return;
    moreHadFocus.current = false;
    end.current?.focus({ preventScroll: true });
  }, [hasMore]);

  const showAll = (): void => {
    root.current?.querySelector<HTMLElement>('[data-value="all"]')?.focus({ preventScroll: true });
    onFilterChange('all');
  };

  const hasProblem = props.problem !== undefined && props.problem !== null;
  const now = props.now ?? Date.now();
  const options = FILTERS.map(({ value, label }) => {
    const count = counts?.[value];
    return {
      value,
      label,
      accessory: count === undefined ? undefined : <span className={styles.count}>{formatCount(count)}</span>,
    };
  });

  let list: ReactElement;
  if (loading) list = <Skeleton />;
  else if (items.length === 0 && hasProblem) list = <div className={styles.empty}>{props.problem}</div>;
  else if (items.length === 0)
    list = (
      <div className={styles.empty}>
        <p>{FILTERS.find((entry) => entry.value === filter)?.empty}</p>
        {filter === 'all' ? null : (
          <Button type="button" size="sm" variant="secondary" onClick={showAll}>
            Show all
          </Button>
        )}
      </div>
    );
  else
    list = (
      <>
        {groupByDay(shown).map((group) => {
          const words = dayTitle(group.day, now);
          const id = `${headingId}-${String(group.day)}`;
          return (
            <section key={group.day} className={styles.group} aria-labelledby={id}>
              <h2 id={id} className={styles.day}>
                {words.title}
                {words.date === null ? null : <span className={styles.dayDate}> {words.date}</span>}
              </h2>
              <ol className={styles.items}>
                {group.items.map((item) => (
                  <Row
                    key={item.id}
                    item={item}
                    feed={props}
                    open={opened.has(item.id)}
                    arrives={arrived.has(item.id)}
                    still={still}
                    onToggle={toggle}
                  />
                ))}
              </ol>
            </section>
          );
        })}
        {hasMore && onMore !== undefined ? (
          <div className={styles.foot}>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              loading={loadingMore}
              onFocus={() => {
                moreHadFocus.current = true;
              }}
              onBlur={() => {
                moreHadFocus.current = false;
              }}
              onClick={() => {
                setPaged(true);
                onMore();
              }}
            >
              Show earlier
            </Button>
          </div>
        ) : paged ? (
          <p ref={end} className={cn(styles.foot, styles.end)} tabIndex={-1}>
            Nothing earlier
          </p>
        ) : null}
      </>
    );

  return (
    <div ref={root} className={cn(styles.root, props.className)}>
      <div className={styles.frame} aria-busy={loading || undefined}>
        <div className={styles.filters}>
          <SegmentedControl
            className={styles.segment}
            options={options}
            value={filter}
            onValueChange={(value) => onFilterChange(value as FeedFilter)}
            label="Filter"
          />
        </div>
        <AnimatePresence initial={false}>
          {news > 0 && !loading ? (
            <motion.div
              key="new"
              className={styles.incoming}
              initial={still ? false : { height: 0, opacity: 0 }}
              animate={{ height: 'auto', opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={
                still ? INSTANT : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } }
              }
            >
              <div className={styles.incomingInner}>
                <button type="button" className={styles.pill} onClick={reveal}>
                  <ArrowUp size={14} strokeWidth={2} aria-hidden="true" />
                  <SwapText text={`${formatCount(news)} new`} />
                </button>
              </div>
            </motion.div>
          ) : null}
        </AnimatePresence>
        <motion.div
          key={loading ? 'loading' : filter}
          className={styles.list}
          initial={still ? false : { opacity: 0, y: motionX.reveal.rise }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: motionX.reveal.duration, ease: motionX.reveal.ease }}
        >
          {hasProblem && !loading && items.length > 0 ? <div className={styles.problem}>{props.problem}</div> : null}
          {list}
        </motion.div>
      </div>
      <p className={styles.srOnly} role="status">
        {loading ? 'Loading' : news > 0 ? formatCountNoun(news, 'new entry', 'new entries') : spoken}
      </p>
    </div>
  );
}
