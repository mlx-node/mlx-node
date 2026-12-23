// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { SearchX } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent, type HTMLMotionProps } from 'motion/react';
import {
  memo,
  useEffect,
  useEffectEvent,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
} from 'react';

import { cn } from '../../../lib/cn';
import { formatNumber } from '../../../lib/format';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { Placeholder } from '../placeholder/placeholder';
import styles from './memory-notes.module.css';
import { matchesWords, presence, searchWords } from './memory-parts';
import {
  MemoryFace,
  MemoryRow,
  type MemoryEdit,
  type MemoryNote,
  type MemoryOwner,
  type MemoryRowProps,
} from './memory-row';
import { MEMORY, type MemoryKind } from './memory-words';

/** A note to show: a new object each time. */
export interface MemoryArrival {
  id: string;
  /**
   * In window coordinates, where a copy of the row starts its flight. Null: something else points to the note, so its
   * row comes into view and takes the focus.
   */
  from: { x: number; y: number } | null;
}

/** The open editor: its note and what was typed. */
export interface MemoryDraft<K extends string = string> extends MemoryEdit<K> {
  id: string;
}

export interface MemoryGroupsProps<K extends string = string> extends MemoryOwner {
  /** In the order to show them. */
  notes: readonly MemoryNote<K>[];
  kinds: readonly MemoryKind<K>[];
  /** The kind to show, or all of them under headings. Default 'all'. */
  view?: K | 'all';
  /** Notes that hold every word in the text or the quote, from every kind. Default ''. */
  query?: string;
  /** The caller has searched: `notes` are what it found for `query`, which only marks the words. */
  isSearched?: boolean;
  /** Notes of each kind in all, when `notes` holds only the first ones. "Show more" past them calls `onMore`. */
  totals?: Partial<Readonly<Record<K, number>>>;
  onMore?: (kind: K) => void;
  /** Kinds whose next notes are on their way. */
  loadingMore?: readonly K[];
  /** The notes are on their way. */
  loading?: boolean;
  /** The note just added or asked for; the row lights up once. It may come before the note is in `notes`. */
  arrival?: MemoryArrival | null;
  /** Rows of one kind before "Show more". Default 40. */
  limit?: number;
  /** What stands in the place of a deleted note that is still in `notes`: a line about it. Null: its row. */
  instead?: (note: MemoryNote<K>) => ReactNode;
  maxLength?: number;
  /** Of the groups' headings. Default 2. */
  headingLevel?: 2 | 3;
  /** Words that were typed and not saved when the list was last here: its note opens with them. */
  draft?: MemoryDraft<K> | null;
  /** Each change in an editor. Null: its note was saved, or the words were given up. */
  onDraft?: (draft: MemoryDraft<K> | null) => void;
  /** A rejection shows its message in the editor and keeps it open. */
  onEdit: (id: string, edit: MemoryEdit<K>) => Promise<void>;
  onPin?: (id: string, pinned: boolean) => void;
  /** Called at once: the caller takes the note out of `notes` and offers Undo. */
  onDelete: (id: string) => void;
  onClearSearch?: () => void;
}

interface Flight {
  id: string;
  n: number;
  from: { x: number; y: number };
  to: { x: number; y: number; w: number };
}

/** The flight's spring looks done a little before this; the row takes over then. */
const FLIGHT_MS = motionTokens.duration.considered * 1000;

/** Rows that "Show more" adds. */
const STEP = 100;
/** More rows than this come and go without motion: each one moves on its own spring. */
const MOVES = 12;

/** What a row can ask for; the same object for as long as the list is there. */
interface RowActions {
  editing: (id: string, isOpen: boolean) => void;
  save: (id: string, edit: MemoryEdit) => Promise<void>;
  pin: (id: string, pinned: boolean) => void;
  remove: (id: string) => void;
  draftOf: (id: string) => MemoryEdit | null;
  draft: (id: string, draft: MemoryEdit) => void;
}

type ByAction = 'onEditingChange' | 'onSave' | 'onPin' | 'onDelete' | 'draftOf' | 'onDraft';

interface RowProps extends Omit<MemoryRowProps, ByAction> {
  actions: RowActions;
  hasPin: boolean;
}

function isSameNote(a: MemoryNote, b: MemoryNote): boolean {
  if (a === b) return true;
  const keys = Object.keys(b) as Array<keyof MemoryNote>;
  return keys.length === Object.keys(a).length && keys.every((key) => a[key] === b[key]);
}

/** A long list draws only the rows that changed. `calm` counts for a row that comes in, so a change of it is none. */
const Row = memo(
  function Row({ actions, hasPin, ...props }: RowProps): ReactElement {
    const { id } = props.note;
    return (
      <MemoryRow
        {...props}
        onEditingChange={(isOpen) => actions.editing(id, isOpen)}
        onSave={(edit) => actions.save(id, edit)}
        onPin={hasPin ? (pinned) => actions.pin(id, pinned) : undefined}
        onDelete={() => actions.remove(id)}
        draftOf={() => actions.draftOf(id)}
        onDraft={(draft) => actions.draft(id, draft)}
      />
    );
  },
  (before, after) =>
    (Object.keys(after) as Array<keyof RowProps>).every(
      (key) =>
        key === 'calm' || (key === 'note' ? isSameNote(before.note, after.note) : Object.is(before[key], after[key])),
    ),
);

const rowsIn = (root: HTMLElement): HTMLElement[] => [...root.querySelectorAll<HTMLElement>('[data-note]')];
/** A row that is leaving stays in the page for a moment. */
const isStaying = (row: HTMLElement): boolean => row.closest('[inert]') === null;

/** False for a new search and for a change of many rows at once. `ids` are the rows shown now, one id on each line. */
function useMoves(ids: string, query: string): boolean {
  const [seen, setSeen] = useState({ ids, query, moves: true });
  if (seen.ids === ids && seen.query === query) return seen.moves;
  const before = new Set(seen.ids.split('\n'));
  const after = new Set(ids.split('\n'));
  const changed = [...after].filter((id) => !before.has(id)).length + [...before].filter((id) => !after.has(id)).length;
  const next = { ids, query, moves: seen.query === query && changed <= MOVES };
  setSeen(next);
  return next.moves;
}

/** The notes in groups by kind. The caller holds the notes, the filter and the search; this holds which row is open. */
export function MemoryGroups<K extends string>(props: MemoryGroupsProps<K>): ReactElement {
  const { notes, kinds, view = 'all', query = '', arrival = null, limit = 40 } = props;
  const still = useStaticMotion();
  const uid = useId();
  const root = useRef<HTMLDivElement>(null);
  const [editing, setEditing] = useState<string | null>(props.draft?.id ?? null);
  const [limits, setLimits] = useState<Record<string, number>>({});
  const [flashes, setFlashes] = useState<Record<string, number>>({});
  const [flight, setFlight] = useState<Flight | null>(null);
  const [said, setSaid] = useState('');
  const counter = useRef(0);
  const arrived = useRef<MemoryArrival | null>(null);
  /** The last row before "Show more" was pressed. */
  const lastRow = useRef<{ id: string; byKey: boolean } | null>(null);

  const words = useMemo(() => searchWords(query), [query]);
  const searching = words.length > 0;
  const headings = searching || view === 'all';
  const isListedBy = (note: MemoryNote<K>, kind: K): boolean =>
    note.kind === kind && (props.isSearched === true || matchesWords([note.text, note.quote], words));
  const groups = kinds
    .map((kind) => {
      const all = notes.filter((note) => isListedBy(note, kind.id));
      const asked = all.findIndex((note) => note.id === arrival?.id);
      const gone = props.instead === undefined ? 0 : all.filter((note) => props.instead?.(note) != null).length;
      const count = Math.max(props.totals?.[kind.id] ?? 0, all.length - gone);
      const shown = Math.min(all.length, Math.max(limits[kind.id] ?? limit, asked + 1));
      return { kind, all, count, shown, rest: count + gone - shown };
    })
    .filter(({ kind, all }) => (headings ? all.length > 0 : kind.id === view));
  const found = groups.reduce((sum, group) => sum + group.count, 0);
  const moves = useMoves(
    groups.flatMap(({ all, shown }) => all.slice(0, shown).map((note) => note.id)).join('\n'),
    query,
  );
  const calm = still || !moves;
  const isListed = (id: string): boolean => groups.some((group) => group.all.some((note) => note.id === id));
  if (editing !== null && !isListed(editing)) setEditing(null);

  const flash = (id: string): void => {
    counter.current += 1;
    const n = counter.current;
    setFlashes((current) => ({ ...current, [id]: n }));
  };

  // Runs with each change of the list: the note may arrive after the word that it did.
  useLayoutEffect(() => {
    if (arrival === null || arrived.current === arrival) return;
    if (root.current === null) return;
    const row = rowsIn(root.current).find((each) => each.dataset.note === arrival.id && isStaying(each));
    if (row === undefined) return;
    arrived.current = arrival;
    const box = row.getBoundingClientRect();
    if (arrival.from === null) {
      row.scrollIntoView({ block: 'center', behavior: still ? 'auto' : 'smooth' });
      row.querySelector<HTMLElement>('[data-control]')?.focus({ preventScroll: true });
      flash(arrival.id);
      return;
    }
    if (still || box.top < 0 || box.top > window.innerHeight) {
      flash(arrival.id);
      return;
    }
    const base = root.current.getBoundingClientRect();
    counter.current += 1;
    setFlight({
      id: arrival.id,
      n: counter.current,
      from: { x: arrival.from.x - base.left, y: arrival.from.y - base.top },
      to: { x: box.left - base.left, y: box.top - base.top, w: box.width },
    });
  }, [arrival, notes, view, query, still]);

  const land = useEffectEvent((done: Flight) => {
    setFlight((current) => (current?.n === done.n ? null : current));
    flash(done.id);
  });
  useEffect(() => {
    if (flight === null) return;
    const timer = window.setTimeout(() => land(flight), FLIGHT_MS);
    return () => window.clearTimeout(timer);
  }, [flight]);

  // The keyboard goes on with the first new row; so does a focus whose button left with the last rows.
  useLayoutEffect(() => {
    const last = lastRow.current;
    if (last === null || root.current === null) return;
    const rows = rowsIn(root.current).filter(isStaying);
    const at = rows.findIndex((row) => row.dataset.note === last.id);
    const next = at === -1 ? undefined : rows[at + 1];
    if (next === undefined || next.parentElement !== rows[at]!.parentElement) return;
    lastRow.current = null;
    if (last.byKey || document.activeElement === document.body)
      next.querySelector<HTMLElement>('[data-control]')?.focus({ preventScroll: true });
  });

  const showMore = (kind: K, all: readonly MemoryNote<K>[], shown: number, byKey: boolean): void => {
    const next = shown + STEP;
    lastRow.current = { id: all[shown - 1]?.id ?? '', byKey };
    setLimits((current) => ({ ...current, [kind]: next }));
    if (next > all.length) props.onMore?.(kind);
  };

  // The focus of a row that leaves goes to the same note in its new group, else to the same control of the next row,
  // else of the one before, else to the list.
  useLayoutEffect(() => {
    const active = document.activeElement;
    if (root.current === null || !(active instanceof HTMLElement) || !root.current.contains(active)) return;
    const row = active.closest<HTMLElement>('[data-note]');
    if (row === null || isStaying(row)) return;
    const rows = rowsIn(root.current);
    const at = rows.indexOf(row);
    const target =
      rows.find((each) => each.dataset.note === row.dataset.note && isStaying(each)) ??
      rows.slice(at + 1).find(isStaying) ??
      rows.slice(0, at).reverse().find(isStaying);
    const control =
      target?.querySelector<HTMLElement>(`[data-control="${active.dataset.control ?? 'edit'}"]`) ??
      target?.querySelector<HTMLElement>('[data-control]');
    (control ?? root.current).focus({ preventScroll: true });
  });

  const latest = useRef(props);
  useLayoutEffect(() => {
    latest.current = props;
  });
  const [actions] = useState<RowActions>(() => ({
    editing: (id, isOpen) => {
      setEditing((current) => (isOpen ? id : current === id ? null : current));
      if (!isOpen) latest.current.onDraft?.(null);
    },
    save: async (id, edit) => {
      await latest.current.onEdit(id, edit as MemoryEdit<K>);
      flash(id);
      setSaid(MEMORY.saved);
    },
    pin: (id, pinned) => latest.current.onPin?.(id, pinned),
    remove: (id) => latest.current.onDelete(id),
    draftOf: (id) => (latest.current.draft?.id === id ? latest.current.draft : null),
    draft: (id, draft) => latest.current.onDraft?.({ id, text: draft.text, kind: draft.kind as K }),
  }));

  const Heading = props.headingLevel === 3 ? 'h3' : 'h2';
  const flying = flight === null ? undefined : notes.find((note) => note.id === flight.id);
  const status = !searching ? said : found === 0 ? MEMORY.noMatch(query.trim()) : MEMORY.matches(found);

  if (props.loading === true)
    return (
      <div className={cn(styles.part, styles.groups)} role="status" aria-label={MEMORY.loading} aria-busy="true">
        {['62%', '46%', '70%', '38%'].map((width) => (
          <div key={width} className={styles.row} aria-hidden="true">
            <div className={styles.rowBody}>
              <div className={styles.rowText}>
                <Placeholder width={width} />
              </div>
              <div className={styles.rowMeta}>
                <Placeholder width={132} />
              </div>
            </div>
          </div>
        ))}
      </div>
    );

  return (
    <div
      ref={root}
      className={cn(styles.part, styles.groups)}
      role="region"
      aria-label={MEMORY.list}
      // Only a script moves the focus here: the last row left while it had it.
      tabIndex={-1}
    >
      <AnimatePresence initial={false} custom={calm}>
        {groups.map(({ kind, all, count, shown, rest }) => {
          const headingId = `${uid}-${kind.id}`;
          return (
            <Fold
              key={kind.id}
              calm={calm}
              className={styles.group}
              role="group"
              aria-labelledby={headings ? headingId : undefined}
              aria-label={headings ? undefined : kind.label}
            >
              <AnimatePresence initial={false} custom={still}>
                {headings ? (
                  <Fold key="heading">
                    <Heading id={headingId} className={styles.groupHeading}>
                      {kind.label}
                      <span className={styles.groupCount}>{formatNumber(count)}</span>
                    </Heading>
                  </Fold>
                ) : null}
              </AnimatePresence>
              <ul className={styles.rows}>
                <AnimatePresence initial={false} custom={calm} presenceAffectsLayout={false}>
                  {all.slice(0, shown).map((note) => (
                    <Row
                      key={note.id}
                      note={note}
                      kinds={kinds}
                      words={words}
                      editing={editing === note.id}
                      landing={flight?.id === note.id}
                      calm={calm}
                      instead={props.instead?.(note)}
                      flash={flashes[note.id]}
                      maxLength={props.maxLength}
                      agent={props.agent}
                      zone={props.zone}
                      actions={actions}
                      hasPin={props.onPin !== undefined}
                    />
                  ))}
                </AnimatePresence>
              </ul>
              {rest > 0 ? (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className={styles.more}
                  loading={props.loadingMore?.includes(kind.id)}
                  onClick={(event) => showMore(kind.id, all, shown, event.detail === 0)}
                >
                  {MEMORY.more(Math.min(rest, STEP))}
                </Button>
              ) : null}
              <AnimatePresence initial={false} custom={still}>
                {all.length === 0 ? (
                  <Fold key="empty">
                    <p className={styles.empty}>{kind.empty}</p>
                  </Fold>
                ) : null}
              </AnimatePresence>
            </Fold>
          );
        })}
        {searching && groups.length === 0 ? (
          <Fold key="no-match">
            <div className={styles.noMatch}>
              <SearchX size={20} strokeWidth={1.75} aria-hidden="true" />
              <p className={styles.noMatchTitle}>{MEMORY.noMatch(query.trim())}</p>
              {props.onClearSearch === undefined ? null : (
                <Button type="button" variant="ghost" size="sm" onClick={props.onClearSearch}>
                  {MEMORY.clearSearch}
                </Button>
              )}
            </div>
          </Fold>
        ) : null}
        {!searching && groups.length === 0 ? (
          <Fold key="none">
            <p className={styles.empty}>{MEMORY.none}</p>
          </Fold>
        ) : null}
      </AnimatePresence>

      {flight !== null && flying !== undefined ? (
        <motion.div
          key={flight.n}
          className={cn(styles.row, styles.flyer)}
          aria-hidden="true"
          style={{ width: flight.to.w }}
          initial={{ x: flight.from.x, y: flight.from.y, opacity: 0 }}
          animate={{ x: flight.to.x, y: flight.to.y, opacity: 1 }}
          transition={{ ...motionX.spring.reshape, opacity: { duration: motionTokens.duration.instant } }}
        >
          <MemoryFace note={flying} agent={props.agent} zone={props.zone} />
          <span className={styles.rowActions} />
        </motion.div>
      ) : null}
      <p className={styles.srOnly} role="status">
        {status}
      </p>
    </div>
  );
}

/** A block that opens and closes its height as it comes and goes. */
function Fold({
  className,
  calm = false,
  children,
  ...rest
}: HTMLMotionProps<'div'> & { calm?: boolean; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const present = useIsPresent();
  return (
    <motion.div
      {...rest}
      inert={!present}
      className={cn(styles.fold, className)}
      custom={still}
      variants={presence}
      initial={calm ? false : 'hidden'}
      animate="shown"
      exit="gone"
    >
      {children}
    </motion.div>
  );
}
