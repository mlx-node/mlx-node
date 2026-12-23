// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import {
  BookmarkPlus,
  CalendarCheck,
  ChevronRight,
  ListChecks,
  Merge,
  PenLine,
  Trash2,
  Undo2,
  type LucideIcon,
} from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useId, useLayoutEffect, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import { momentWords } from '../../../lib/personal/moment-words';
import { Button } from '../../arc/button/button';
import { Swap } from '../connector-list/connector-list';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './memory-notes.module.css';
import { Facts, failureText, presence } from './memory-parts';
import { MEMORY, type MemoryAuthor } from './memory-words';

/** One change of a note. */
export interface MemoryChange {
  id: number;
  noteId: string;
  at: number;
  by: MemoryAuthor;
  /** `end`: the note is over and no longer used. */
  op: 'add' | 'edit' | 'forget' | 'restore' | 'merge' | 'end';
  /** After the change; before it for `forget`, `end` and `merge`. */
  text: string;
  /** Before an edit. */
  before: string | null;
  /** The changes of one nightly tidy share a batch, and one Undo. */
  batch: string | null;
  undone: boolean;
  /** An undo would work now. Without it the line offers none. */
  canUndo?: boolean;
}

export interface MemoryLearnedProps {
  /** Newest first. */
  changes: readonly MemoryChange[];
  /** Default "Learned in the last 7 days". Null draws no heading, for a panel that has its own. */
  title?: string | null;
  /** Default 2. */
  headingLevel?: 2 | 3;
  /** Lines before "Show all". Default 5. */
  limit?: number;
  /** Where a day begins. Default the zone of this window. */
  zone?: string;
  /** A rejection shows its message in the line. */
  onUndo: (change: MemoryChange) => Promise<void>;
  /** Takes back every change of one tidy. Omit to offer no Undo for it. */
  onUndoBatch?: (batch: string) => Promise<void>;
  /** Opens a note that is still there. */
  onOpen?: (noteId: string) => void;
}

const ICONS: Record<MemoryChange['op'], LucideIcon> = {
  add: BookmarkPlus,
  edit: PenLine,
  forget: Trash2,
  restore: Undo2,
  merge: Merge,
  end: CalendarCheck,
};

/** The note is no longer there after these. */
const GONE: ReadonlySet<MemoryChange['op']> = new Set(['forget', 'end', 'merge']);

interface Line {
  key: string;
  changes: MemoryChange[];
}

/** One line for each change; the neighbours of one batch share a line. */
function linesOf(changes: readonly MemoryChange[]): Line[] {
  const lines: Line[] = [];
  for (const change of changes) {
    const last = lines.at(-1);
    if (last !== undefined && change.batch !== null && last.changes[0]!.batch === change.batch)
      last.changes.push(change);
    else
      lines.push({ key: change.batch === null ? `change:${change.id}` : `batch:${change.batch}`, changes: [change] });
  }
  return lines;
}

const when = (change: MemoryChange, zone: string | undefined): string[] => [
  MEMORY.changeBy[change.by],
  momentWords(change.at, Date.now(), zone),
];

/** What was noted, changed or forgotten lately, each with Undo. It fits a side panel. */
export function MemoryLearned(props: MemoryLearnedProps): ReactElement {
  const { changes, title = MEMORY.learned, limit = 5 } = props;
  const still = useStaticMotion();
  const uid = useId();
  const [all, setAll] = useState(false);
  const lines = linesOf(changes);
  const Heading = props.headingLevel === 3 ? 'h3' : 'h2';
  return (
    <section
      className={cn(styles.part, styles.learned)}
      aria-labelledby={title === null ? undefined : `${uid}-title`}
      aria-label={title === null ? MEMORY.learned : undefined}
    >
      {title === null ? null : (
        <Heading id={`${uid}-title`} className={styles.groupHeading}>
          {title}
          {lines.length === 0 ? null : <span className={styles.groupCount}>{lines.length}</span>}
        </Heading>
      )}
      {lines.length === 0 ? <p className={styles.empty}>{MEMORY.learnedNone}</p> : null}
      <ul id={`${uid}-list`} className={styles.rows}>
        <AnimatePresence initial={false} custom={still}>
          {(all ? lines : lines.slice(0, limit)).map((line) => (
            <motion.li
              key={line.key}
              className={styles.fold}
              custom={still}
              variants={presence}
              initial="hidden"
              animate="shown"
              exit="gone"
            >
              {line.changes.length === 1 ? (
                <ChangeLine
                  change={line.changes[0]!}
                  zone={props.zone}
                  onUndo={undoOf(line, props)}
                  onOpen={props.onOpen}
                />
              ) : (
                <BatchLine
                  changes={line.changes}
                  zone={props.zone}
                  onUndo={undoOf(line, props)}
                  onOpen={props.onOpen}
                />
              )}
            </motion.li>
          ))}
        </AnimatePresence>
      </ul>
      {lines.length > limit ? (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className={styles.more}
          aria-expanded={all}
          aria-controls={`${uid}-list`}
          onClick={() => setAll(!all)}
        >
          {all ? MEMORY.learnedLess : MEMORY.learnedAll(lines.length)}
        </Button>
      ) : null}
    </section>
  );
}

/** One of a batch is enough: its Undo takes back what it can. */
function undoOf(line: Line, props: MemoryLearnedProps): (() => Promise<void>) | undefined {
  const first = line.changes.find((change) => !change.undone && change.canUndo === true);
  if (first === undefined) return undefined;
  if (first.batch === null) return () => props.onUndo(first);
  const { batch } = first;
  const { onUndoBatch } = props;
  return onUndoBatch === undefined ? undefined : () => onUndoBatch(batch);
}

function ChangeLine({
  change,
  zone,
  onUndo,
  onOpen,
}: {
  change: MemoryChange;
  zone: string | undefined;
  onUndo: (() => Promise<void>) | undefined;
  onOpen?: (noteId: string) => void;
}): ReactElement {
  return (
    <LearnedLine
      icon={ICONS[change.op]}
      meta={when(change, zone)}
      undone={change.undone}
      onUndo={onUndo}
      onUndoWord={MEMORY.undoOf(change.text)}
    >
      <ChangeText change={change} onOpen={onOpen} />
    </LearnedLine>
  );
}

/** What happened is the icon for the eye, and a word for a screen reader. */
function ChangeText({ change, onOpen }: { change: MemoryChange; onOpen?: (noteId: string) => void }): ReactElement {
  const gone = change.undone || GONE.has(change.op);
  return (
    <>
      <span className={styles.srOnly}>{`${MEMORY.ops[change.op]}: `}</span>
      {onOpen === undefined || gone ? (
        <span data-gone={gone ? '' : undefined}>{change.text}</span>
      ) : (
        <button type="button" className={styles.learnedOpen} onClick={() => onOpen(change.noteId)}>
          {change.text}
        </button>
      )}
      {change.op !== 'edit' || change.before === null ? null : (
        <span className={styles.learnedWas}>{MEMORY.was(change.before)}</span>
      )}
    </>
  );
}

function BatchLine({
  changes,
  zone,
  onUndo,
  onOpen,
}: {
  changes: readonly MemoryChange[];
  zone: string | undefined;
  onUndo: (() => Promise<void>) | undefined;
  onOpen?: (noteId: string) => void;
}): ReactElement {
  const still = useStaticMotion();
  const listId = useId();
  const [open, setOpen] = useState(false);
  const name = MEMORY.tidied(changes.length);
  return (
    <LearnedLine
      icon={ListChecks}
      meta={when(changes[0]!, zone)}
      undone={changes.every((change) => change.undone)}
      onUndo={onUndo}
      onUndoWord={MEMORY.undoOf(name)}
      after={
        <AnimatePresence initial={false} custom={still}>
          {open ? (
            <motion.ul
              key="list"
              id={listId}
              className={cn(styles.fold, styles.batch)}
              custom={still}
              variants={presence}
              initial="hidden"
              animate="shown"
              exit="gone"
            >
              {changes.map((change) => (
                <li key={change.id}>
                  <ChangeText change={change} onOpen={onOpen} />
                </li>
              ))}
            </motion.ul>
          ) : null}
        </AnimatePresence>
      }
    >
      <button
        type="button"
        className={styles.learnedOpen}
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        onClick={() => setOpen(!open)}
      >
        {name}
        <ChevronRight className={styles.chevron} size={14} strokeWidth={1.75} aria-hidden="true" />
      </button>
    </LearnedLine>
  );
}

function LearnedLine({
  icon: Icon,
  meta,
  undone,
  onUndo,
  onUndoWord,
  after,
  children,
}: {
  icon: LucideIcon;
  meta: readonly string[];
  undone: boolean;
  onUndo: (() => Promise<void>) | undefined;
  onUndoWord: string;
  after?: ReactNode;
  children: ReactNode;
}): ReactElement {
  const root = useRef<HTMLDivElement>(null);
  const [working, setWorking] = useState(false);
  const [error, setError] = useState('');
  const hasUndo = !undone && onUndo !== undefined;
  const undoButton = useRef<HTMLButtonElement>(null);
  // The Undo button goes away with the first news of it, which can come before the answer.
  useLayoutEffect(() => {
    const active = document.activeElement;
    if (!hasUndo && active !== null && active === undoButton.current) root.current?.focus({ preventScroll: true });
  }, [hasUndo]);
  const undo = (): void => {
    if (working || onUndo === undefined) return;
    setWorking(true);
    setError('');
    onUndo().then(
      () => {
        setWorking(false);
        if (root.current?.contains(document.activeElement) === true) root.current.focus({ preventScroll: true });
      },
      (reason: unknown) => {
        setWorking(false);
        setError(failureText(reason, MEMORY.undoFailed));
      },
    );
  };
  return (
    <div ref={root} className={styles.learnedLine} data-undone={undone ? '' : undefined} tabIndex={-1}>
      <Icon className={styles.learnedIcon} size={15} strokeWidth={1.75} aria-hidden="true" />
      <div className={styles.learnedText}>
        <div className={styles.learnedWords}>{children}</div>
        <p className={styles.learnedMeta} data-error={error === '' ? undefined : ''} role="status">
          {error === '' ? <Facts facts={meta} /> : error}
        </p>
        {after}
      </div>
      <Swap swapKey={undone ? 'undone' : hasUndo ? 'undo' : 'none'} className={styles.learnedEnd}>
        {undone ? (
          <span className={styles.learnedUndone}>{MEMORY.undone}</span>
        ) : !hasUndo ? null : (
          <Button
            ref={undoButton}
            type="button"
            variant="ghost"
            size="sm"
            loading={working}
            aria-label={onUndoWord}
            onClick={undo}
          >
            {MEMORY.undo}
          </Button>
        )}
      </Swap>
    </div>
  );
}
