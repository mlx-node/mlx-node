// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { SearchX } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent, type HTMLMotionProps } from 'motion/react';
import {
  useEffect,
  useEffectEvent,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
} from 'react';

import { cn } from '../../../lib/cn';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { Placeholder } from '../placeholder/placeholder';
import styles from './memory-notes.module.css';
import { matchesWords, presence, searchWords } from './memory-parts';
import { MemoryFace, MemoryRow, type MemoryEdit, type MemoryNote } from './memory-row';
import { MEMORY, type MemoryKind } from './memory-words';

/** A note to show: a new object each time. */
export interface MemoryArrival {
  id: string;
  /** In window coordinates, where a copy of the row starts its flight. Null: the row is scrolled into view instead. */
  from: { x: number; y: number } | null;
}

export interface MemoryGroupsProps<K extends string = string> {
  /** In the order to show them. */
  notes: readonly MemoryNote<K>[];
  kinds: readonly MemoryKind<K>[];
  /** The kind to show, or all of them under headings. Default 'all'. */
  view?: K | 'all';
  /** Notes that hold every word in the text or the quote, from every kind. Default ''. */
  query?: string;
  /** The notes are on their way. */
  loading?: boolean;
  /** The note just added or asked for; the row lights up once. It may come before the note is in `notes`. */
  arrival?: MemoryArrival | null;
  /** Rows of one kind before "Show more". Default 40. */
  limit?: number;
  maxLength?: number;
  /** Of the groups' headings. Default 2. */
  headingLevel?: 2 | 3;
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

const rowsIn = (root: HTMLElement): HTMLElement[] => [...root.querySelectorAll<HTMLElement>('[data-note]')];
/** A row that is leaving stays in the page for a moment. */
const isStaying = (row: HTMLElement): boolean => row.closest('[inert]') === null;

/** The notes in groups by kind. The caller holds the notes, the filter and the search; this holds which row is open. */
export function MemoryGroups<K extends string>(props: MemoryGroupsProps<K>): ReactElement {
  const { notes, kinds, view = 'all', query = '', arrival = null, limit = 40 } = props;
  const still = useStaticMotion();
  const uid = useId();
  const root = useRef<HTMLDivElement>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [limits, setLimits] = useState<Record<string, number>>({});
  const [flashes, setFlashes] = useState<Record<string, number>>({});
  const [flight, setFlight] = useState<Flight | null>(null);
  const [said, setSaid] = useState('');
  const counter = useRef(0);
  const arrived = useRef<MemoryArrival | null>(null);

  const words = searchWords(query);
  const searching = words.length > 0;
  const headings = searching || view === 'all';
  const groups = kinds
    .map((kind) => {
      const all = notes.filter((note) => note.kind === kind.id && matchesWords([note.text, note.quote], words));
      const asked = all.findIndex((note) => note.id === arrival?.id);
      return { kind, all, shown: Math.max(limits[kind.id] ?? limit, asked + 1) };
    })
    .filter(({ kind, all }) => (headings ? all.length > 0 : kind.id === view));
  const found = groups.reduce((sum, group) => sum + group.all.length, 0);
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

  const save = async (note: MemoryNote<K>, edit: MemoryEdit<K>): Promise<void> => {
    await props.onEdit(note.id, edit);
    flash(note.id);
    setSaid(MEMORY.saved);
  };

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
      <AnimatePresence initial={false} custom={still}>
        {groups.map(({ kind, all, shown }) => {
          const headingId = `${uid}-${kind.id}`;
          return (
            <Fold
              key={kind.id}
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
                      <span className={styles.groupCount}>{all.length}</span>
                    </Heading>
                  </Fold>
                ) : null}
              </AnimatePresence>
              <ul className={styles.rows}>
                <AnimatePresence initial={false} custom={still}>
                  {all.slice(0, shown).map((note) => (
                    <MemoryRow
                      key={note.id}
                      note={note}
                      kinds={kinds}
                      words={words}
                      editing={editing === note.id}
                      landing={flight?.id === note.id}
                      flash={flashes[note.id]}
                      maxLength={props.maxLength}
                      onEditingChange={(open) =>
                        setEditing((current) => (open ? note.id : current === note.id ? null : current))
                      }
                      onSave={(edit) => save(note, edit)}
                      onPin={props.onPin === undefined ? undefined : (pinned) => props.onPin?.(note.id, pinned)}
                      onDelete={() => props.onDelete(note.id)}
                    />
                  ))}
                </AnimatePresence>
              </ul>
              {all.length > shown ? (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className={styles.more}
                  onClick={() => setLimits((current) => ({ ...current, [kind.id]: shown + 100 }))}
                >
                  {MEMORY.more(all.length - shown)}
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
        {searching && found === 0 ? (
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
        {!searching && view === 'all' && found === 0 ? (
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
          <MemoryFace note={flying} />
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
function Fold({ className, children, ...rest }: HTMLMotionProps<'div'> & { children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const present = useIsPresent();
  return (
    <motion.div
      {...rest}
      inert={!present}
      className={cn(styles.fold, className)}
      custom={still}
      variants={presence}
      initial="hidden"
      animate="shown"
      exit="gone"
    >
      {children}
    </motion.div>
  );
}
