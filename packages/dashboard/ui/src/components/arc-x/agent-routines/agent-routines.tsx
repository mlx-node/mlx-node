// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { AnimatePresence, motion, useIsPresent } from 'motion/react';
import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './agent-routines.module.css';
import { RoutineDetails } from './routine-details';
import { Collapse, grow, useMovingClip } from './routine-parts';
import { RoutineRow, type RowMove, type RoutinesPause } from './routine-row';
import type { RoutineItem, RoutineKind, RoutinePauseUntil, RoutineRun } from './routine-types';
import { ROUTINES } from './routine-words';

export type { RoutinesPause } from './routine-row';
export * from './routine-types';
export { ROUTINES } from './routine-words';

/** The order of the groups. */
export const ROUTINE_KINDS: readonly RoutineKind[] = ['routine', 'monitor', 'reminder', 'task'];

export interface AgentRoutinesProps<T extends RoutineItem = RoutineItem> {
  /** All that is shown, in the order inside each group. A filter is the page's: give fewer items. */
  items: readonly T[];
  /** The page's clock, ms. Times are worded against it. */
  now: number;
  /** The open row; null when none is. */
  openId: string | null;
  onOpenChange: (id: string | null) => void;
  /** All of them in one card with this title, in the order they have. Default: one card for each kind. */
  title?: string;
  /** One quiet line under the title of a kind. */
  notes?: Partial<Record<RoutineKind, string>>;
  /** The last runs of the open row, newest first; undefined while they load. */
  runs?: readonly RoutineRun[];
  /** In their place when they did not load. */
  runsProblem?: ReactNode;
  /** The last report of the open row, rendered by the page. */
  report?: ReactNode;
  /** First in the open row: what the user has to decide about it, such as a proposed change. */
  notice?: ReactNode;
  /** The run in progress and its step, shown in the row it belongs to. */
  current?: { runId: string; step: string } | null;
  /** All but reminders waits, so no row shows a next time that will not come. */
  pause?: RoutinesPause | null;
  /** The brief is switched off, so what goes there comes as a message without a notification. */
  isBriefOff?: boolean;
  /** The home folder, so a path reads as `~/…`. */
  home?: string | null;
  onToggle: (item: T, on: boolean) => void;
  onRun?: (item: T) => void;
  onStop?: (item: T, run: RoutineRun) => void;
  /** Off until a time. The switch pauses it until the user turns it on. */
  onPause?: (item: T, until: RoutinePauseUntil) => void;
  onEdit?: (item: T) => void;
  onDelete?: (item: T) => void;
  /** "What it did" of one run. */
  onOpenRun?: (run: RoutineRun) => void;
  /** The form of a new one, above the groups. */
  composer?: ReactNode;
  /** The row that is being changed: `form` takes the place of its details, and the row stays open until this is null. */
  editing?: { id: string; form: ReactNode } | null;
  /** Shown when there are no items and no composer. */
  empty?: ReactNode;
  className?: string;
}

function Group(props: {
  title: string;
  note?: string;
  items: readonly RoutineItem[];
  children: ReactNode;
}): ReactElement {
  const { items, note } = props;
  const id = useId();
  const still = useStaticMotion();
  const clip = useMovingClip<HTMLElement>();
  const all = items.filter((item) => item.state !== 'ended').length;
  const on = items.filter((item) => item.state === 'on').length;
  return (
    <motion.section
      {...clip}
      className={styles.grow}
      aria-labelledby={id}
      custom={still}
      variants={grow}
      initial="gone"
      animate="shown"
      exit="gone"
    >
      <div className={styles.group}>
        <header className={styles.header}>
          <h2 id={id} className={styles.title}>
            {props.title}
          </h2>
          {all > 0 ? <p className={styles.count}>{ROUTINES.on(on, all)}</p> : null}
          {note === undefined ? null : <p className={styles.note}>{note}</p>}
        </header>
        <ul className={styles.list} aria-labelledby={id}>
          <AnimatePresence initial={false} custom={still}>
            {props.children}
          </AnimatePresence>
        </ul>
      </div>
    </motion.section>
  );
}

/** One polite sentence when a run starts or ends, for whoever does not see the row change. */
function useRunNews(items: readonly RoutineItem[]): string {
  const [news, setNews] = useState('');
  const seen = useRef(new Map<string, string | null>());
  useEffect(() => {
    const next = new Map<string, string | null>();
    for (const item of items) {
      const running = item.live?.state === 'running' ? item.live.id : null;
      const was = seen.current.get(item.id);
      next.set(item.id, running);
      if (was === undefined || was === running) continue;
      const result = item.last?.result ?? null;
      if (running !== null) setNews(`${item.title}: ${ROUTINES.running}`);
      else if (result !== null) setNews(`${item.title}: ${ROUTINES.results[result]}`);
    }
    seen.current = next;
  }, [items]);
  return news;
}

function RowBox(props: { open: boolean; id: string; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const clip = useMovingClip<HTMLLIElement>();
  const isPresent = useIsPresent();
  return (
    <motion.li
      {...clip}
      className={cn(styles.item, styles.grow)}
      data-row={props.id}
      data-open={props.open ? '' : undefined}
      inert={!isPresent}
      custom={still}
      variants={grow}
      initial="gone"
      animate="shown"
      exit="gone"
    >
      {props.children}
    </motion.li>
  );
}

/**
 * Everything Personal does by itself, one card for each kind. A row opens in place with its rules and its last runs, or with the
 * form that changes it. The page owns the data and the open row; every action is a callback.
 */
export function AgentRoutines<T extends RoutineItem = RoutineItem>(props: AgentRoutinesProps<T>): ReactElement {
  const { items, now, openId, runs, title, notes, isBriefOff = false, editing = null, current = null } = props;
  const still = useStaticMotion();
  const root = useRef<HTMLDivElement>(null);
  const names = useRef(new Map<string, HTMLButtonElement>());
  const editId = editing?.id ?? null;
  const rows =
    title === undefined ? ROUTINE_KINDS.flatMap((kind) => items.filter((item) => item.kind === kind)) : [...items];
  const news = useRunNews(items);
  const hasComposer = props.composer !== undefined && props.composer !== null && props.composer !== false;

  const onMove = (from: string, move: RowMove): void => {
    const at = rows.findIndex((item) => item.id === from);
    const target =
      move === 'first' ? 0 : move === 'last' ? rows.length - 1 : Math.min(rows.length - 1, Math.max(0, at + move));
    const next = rows[target];
    if (next !== undefined) names.current.get(next.id)?.focus();
  };

  // Focus follows a row that left or a form that closed: to the row that took its place, or to the title of the changed one.
  const deleted = useRef<string | null>(null);
  const before = useRef<{ rows: readonly string[]; editId: string | null }>({ rows: [], editId: null });
  useLayoutEffect(() => {
    const was = before.current;
    const ids = rows.map((item) => item.id);
    before.current = { rows: ids, editId };
    const active = document.activeElement;
    const box = active?.closest<HTMLElement>('[data-row]') ?? null;
    const isHere = box !== null && root.current?.contains(box) === true;
    if (was.editId !== null && was.editId !== editId && ids.includes(was.editId)) {
      if (active === document.body || (isHere && box.dataset.row === was.editId)) {
        names.current.get(was.editId)?.focus({ preventScroll: true });
      }
      return;
    }
    // Right after Delete, focus still is in the menu that closes.
    const isInMenu = active === document.body || active?.closest('[role="menu"]') != null;
    const left = isHere ? box.dataset.row! : isInMenu ? deleted.current : null;
    if (left === null || ids.includes(left)) return;
    deleted.current = null;
    const at = was.rows.indexOf(left);
    const near =
      was.rows.slice(at + 1).find((id) => ids.includes(id)) ?? was.rows.slice(0, at).findLast((id) => ids.includes(id));
    if (near === undefined) root.current?.focus({ preventScroll: true });
    else names.current.get(near)?.focus({ preventScroll: true });
  });

  const rowOf = (item: T): ReactElement => {
    const isEdited = editId === item.id;
    const open = openId === item.id || isEdited;
    const { live, last } = item;
    const { onRun, onStop, onPause, onEdit, onDelete } = props;
    const edit = onEdit === undefined ? undefined : () => onEdit(item);
    const whyOf = (id: string): string =>
      last?.id === id ? last.why : ((openId === item.id ? runs?.find((run) => run.id === id)?.why : undefined) ?? '');
    return (
      <RowBox key={item.id} id={item.id} open={open}>
        <RoutineRow
          ref={(node) => {
            if (node === null) names.current.delete(item.id);
            else names.current.set(item.id, node);
          }}
          item={item}
          now={now}
          home={props.home ?? null}
          pause={props.pause ?? null}
          isBriefOff={isBriefOff}
          step={current !== null && live?.id === current.runId ? current.step : null}
          open={open}
          body={
            isEdited ? (
              <div key="form" className={styles.form}>
                {editing!.form}
              </div>
            ) : (
              <RoutineDetails
                key="details"
                item={item}
                now={now}
                home={props.home ?? null}
                isBriefOff={isBriefOff}
                runs={runs}
                runsProblem={props.runsProblem}
                report={props.report}
                notice={props.notice}
                onEdit={edit}
                onAgain={() => props.onToggle(item, true)}
                onOpenRun={props.onOpenRun}
              />
            )
          }
          whyOf={whyOf}
          isMixed={title !== undefined}
          onOpenChange={(next) => props.onOpenChange(next ? item.id : null)}
          onMove={(move) => onMove(item.id, move)}
          onToggle={(on) => props.onToggle(item, on)}
          onRun={onRun === undefined ? undefined : () => onRun(item)}
          onStop={onStop === undefined || live === null ? undefined : () => onStop(item, live)}
          onPause={onPause === undefined ? undefined : (until) => onPause(item, until)}
          onEdit={edit}
          onDelete={
            onDelete === undefined
              ? undefined
              : () => {
                  deleted.current = item.id;
                  onDelete(item);
                }
          }
        />
      </RowBox>
    );
  };

  return (
    <div
      ref={root}
      className={cn(styles.root, props.className)}
      role="group"
      aria-label={title ?? ROUTINES.list}
      tabIndex={-1}
      data-routines=""
    >
      <Collapse open={hasComposer}>
        <div className={styles.composer}>{props.composer}</div>
      </Collapse>
      <AnimatePresence initial={false} custom={still}>
        {title !== undefined ? (
          rows.length === 0 ? null : (
            <Group key="all" title={title} items={rows}>
              {rows.map(rowOf)}
            </Group>
          )
        ) : (
          ROUTINE_KINDS.map((kind) => {
            const own = rows.filter((item) => item.kind === kind);
            return own.length === 0 ? null : (
              <Group key={kind} title={ROUTINES.groups[kind]} note={notes?.[kind]} items={own}>
                {own.map(rowOf)}
              </Group>
            );
          })
        )}
      </AnimatePresence>
      {rows.length === 0 && !hasComposer ? props.empty : null}
      <p className={styles.srOnly} role="status">
        {news}
      </p>
    </div>
  );
}
