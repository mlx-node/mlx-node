// Adapted from the Arc Pro component connector-setup (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Check, ChevronDown, CircleAlert, TriangleAlert } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent, type Transition } from 'motion/react';
import { type KeyboardEvent, type ReactElement, type ReactNode, useState } from 'react';

import { Button } from '../../arc/button/button';
import { LiveLabel } from '../live-label/live-label';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './connector-list.module.css';

const cx = (...names: (string | false | null | undefined)[]): string => names.filter(Boolean).join(' ');

/**
 * quiet: what the app does or who is connected. live: work in flight, with a shimmer. warning: one part needs the
 * person while the rest works. error: something to fix.
 */
export type ConnectorLineTone = 'quiet' | 'live' | 'warning' | 'error';

export interface ConnectorLine {
  text: string;
  tone: ConnectorLineTone;
}

/** One crossfade between keyed contents stacked in one grid cell: the old one leaves fast, the new one rises 2px. */
export function Swap({
  swapKey,
  children,
  className,
}: {
  swapKey: string;
  children: ReactNode;
  className?: string;
}): ReactElement {
  return (
    <span className={cx(styles.swap, className)}>
      <AnimatePresence initial={false}>
        <SwapItem key={swapKey}>{children}</SwapItem>
      </AnimatePresence>
    </span>
  );
}

/** The leaving copy stops taking clicks and drops out of the accessibility tree the moment it starts to fade. */
function SwapItem({ children }: { children: ReactNode }): ReactElement {
  const present = useIsPresent();
  const still = useStaticMotion();
  return (
    <motion.span
      className={styles.swapItem}
      data-leaving={present ? undefined : ''}
      aria-hidden={present ? undefined : true}
      initial={still ? { opacity: 0 } : { opacity: 0, y: motionX.swap.rise }}
      animate={{ opacity: 1, y: 0, transition: still ? { duration: 0 } : motionX.swap.in }}
      exit={{ opacity: 0, y: 0, transition: still ? { duration: 0 } : motionX.swap.out }}
    >
      {children}
    </motion.span>
  );
}

function LineBody({ line }: { line: ConnectorLine }): ReactElement {
  if (line.tone === 'live') return <LiveLabel active>{line.text}</LiveLabel>;
  if (line.tone === 'warning')
    return (
      <span className={styles.errorLine}>
        <TriangleAlert className={styles.warnIcon} size={14} strokeWidth={1.75} aria-hidden="true" />
        <span className={styles.lineText}>{line.text}</span>
      </span>
    );
  if (line.tone === 'error')
    return (
      <span className={styles.errorLine}>
        <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
        <span className={styles.lineText}>{line.text}</span>
      </span>
    );
  return <span className={styles.lineText}>{line.text}</span>;
}

export interface ConnectorListProps {
  /** The group's accessible name. */
  label: string;
  /** One line under the rows: what leaves the machine. */
  footer?: ReactNode;
  /** `ConnectorRow`s. */
  children: ReactNode;
}

/** A card of apps, one row each: a mark, a name, a status line that swaps, an action, and details under it. */
export function ConnectorList({ label, footer, children }: ConnectorListProps): ReactElement {
  return (
    <div className={styles.root} role="group" aria-label={label}>
      <ul className={styles.list}>{children}</ul>
      {footer === undefined ? null : <div className={styles.footer}>{footer}</div>}
    </div>
  );
}

export interface ConnectorRowProps {
  name: string;
  /** A 20px mark. */
  mark: ReactNode;
  line: ConnectorLine;
  /** Changes when the action changes, so the action crossfades. */
  actionKey: string;
  action?: ReactNode;
  /** 0 to 1: the hairline under the text while a connection is in flight; null hides it. */
  progress?: number | null;
  /** A line under the main row that stays with the details closed. */
  notice?: ReactNode;
  /** The id of the details region, for the toggle's aria-controls. */
  detailsId: string;
  open: boolean;
  details?: ReactNode;
  /** False while the line only says the row is loading: the line that follows it is not read out. Default true. */
  settled?: boolean;
  /** A part of the row above it: lower, indented to that row's text, with a line from mark to mark. It has no details. */
  nested?: boolean;
}

export function ConnectorRow({
  name,
  mark,
  line,
  actionKey,
  action,
  progress = null,
  notice,
  detailsId,
  open,
  details,
  settled = true,
  nested = false,
}: ConnectorRowProps): ReactElement {
  const still = useStaticMotion();
  // A changed line is read out once. The first one is not, nor a loading line or the one that replaces it, so opening
  // the page stays quiet.
  const [seen, setSeen] = useState({ text: line.text, settled });
  const [said, setSaid] = useState('');
  if (seen.text !== line.text || seen.settled !== settled) {
    setSeen({ text: line.text, settled });
    if (seen.settled && settled && seen.text !== line.text) setSaid(`${name}: ${line.text}`);
  }
  const live = progress !== null;
  const shown = open && details !== undefined;
  const height: Transition = still
    ? { duration: 0 }
    : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } };
  return (
    <li className={styles.row} data-active={live || shown || undefined} data-nested={nested || undefined}>
      <div className={styles.rowMain}>
        <span className={styles.mark} aria-hidden="true">
          {mark}
        </span>
        <span className={styles.text}>
          <span className={styles.name}>{name}</span>
          <Swap
            swapKey={`${line.tone}:${line.text}`}
            className={cx(styles.line, line.tone === 'error' && styles.lineError)}
          >
            <LineBody line={line} />
          </Swap>
        </span>
        <span className={styles.actionSlot}>
          <Swap swapKey={actionKey} className={styles.actionSwap}>
            {action}
          </Swap>
        </span>
        <AnimatePresence initial={false}>
          {live ? (
            <motion.span
              key="progress"
              className={styles.track}
              aria-hidden="true"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: still ? 0 : motionX.swap.in.duration }}
            >
              <motion.span
                className={styles.fill}
                initial={{ scaleX: 0 }}
                animate={{ scaleX: progress }}
                transition={still ? { duration: 0 } : motionX.spring.expand}
              />
            </motion.span>
          ) : null}
        </AnimatePresence>
      </div>
      {notice === undefined || notice === null ? null : (
        <p className={styles.notice} role="alert">
          {notice}
        </p>
      )}
      <AnimatePresence initial={false}>
        {shown ? (
          <motion.div
            key="details"
            id={detailsId}
            className={styles.detailsClip}
            role="region"
            aria-label={name}
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={height}
          >
            <div className={styles.details}>{details}</div>
          </motion.div>
        ) : null}
      </AnimatePresence>
      <span className={styles.srOnly} role="status" aria-live="polite">
        {said}
      </span>
    </li>
  );
}

export interface ConnectorActionProps {
  label: string;
  /** The full name for a screen reader, with the app in it. */
  ariaLabel?: string;
  /** accent: Connect and Retry. quiet: everything else. */
  tone?: 'accent' | 'quiet';
  /** A 16px mark before the label. */
  icon?: ReactNode;
  loading?: boolean;
  disabled?: boolean;
  onClick: () => void;
}

/** A compact row action: the shared Button at 32px. */
export function ConnectorAction({
  label,
  ariaLabel,
  tone = 'quiet',
  icon,
  loading,
  disabled,
  onClick,
}: ConnectorActionProps): ReactElement {
  return (
    <Button
      type="button"
      size="sm"
      variant={tone === 'accent' ? 'secondary' : 'ghost'}
      className={cx(styles.action, tone === 'accent' && styles.accent)}
      aria-label={ariaLabel}
      loading={loading}
      disabled={disabled}
      onClick={onClick}
    >
      {icon}
      {label}
    </Button>
  );
}

export interface ConnectorToggleProps {
  /** "Connected". Hidden on a narrow card; `ariaLabel` keeps the whole name. */
  label: string;
  ariaLabel: string;
  /** A green check before the label: the app works. */
  ok: boolean;
  open: boolean;
  controls: string;
  onToggle: () => void;
}

/** "Connected ▾": opens and closes the row's details. */
export function ConnectorToggle({
  label,
  ariaLabel,
  ok,
  open,
  controls,
  onToggle,
}: ConnectorToggleProps): ReactElement {
  return (
    <Button
      type="button"
      size="sm"
      variant="ghost"
      className={cx(styles.action, styles.toggle)}
      aria-expanded={open}
      aria-controls={controls}
      aria-label={ariaLabel}
      onClick={onToggle}
    >
      {ok ? <Check className={styles.ok} size={16} strokeWidth={2} aria-hidden="true" /> : null}
      <span className={styles.toggleLabel}>{label}</span>
      <ChevronDown
        className={styles.chevron}
        data-open={open || undefined}
        size={16}
        strokeWidth={1.75}
        aria-hidden="true"
      />
    </Button>
  );
}

export interface ConnectorChecksProps {
  /** "Portato can". Only `layout="list"` shows it; the others name the list for a screen reader. */
  label: string;
  checks: readonly string[];
  /**
   * list: the label over one check per line. line: up to three checks on one line. columns: four or more, in two
   * columns when there is room. Default list.
   */
  layout?: 'list' | 'line' | 'columns';
}

/** What the app may do there, one check each. Nothing when the list is empty. */
export function ConnectorChecks({ label, checks, layout = 'list' }: ConnectorChecksProps): ReactElement | null {
  if (checks.length === 0) return null;
  if (layout !== 'list')
    return (
      <ul className={layout === 'line' ? styles.checkLine : styles.checkColumns} aria-label={label}>
        {checks.map((check) => (
          <li key={check} className={styles.check}>
            <Check size={16} strokeWidth={1.75} aria-hidden="true" />
            <span className={styles.checkText}>{check}</span>
          </li>
        ))}
      </ul>
    );
  return (
    <div className={styles.can}>
      <span className={styles.canLabel}>{label}</span>
      <ul className={styles.checks}>
        {checks.map((check) => (
          <li key={check} className={styles.check}>
            <Check size={16} strokeWidth={1.75} aria-hidden="true" />
            <span className={styles.checkText}>{check}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export interface ConnectorRemove {
  /** "Disconnect". */
  label: string;
  /** "Remove access?" */
  question: string;
  /** What removing does, under the question. */
  note?: string;
  keepLabel: string;
  /** The confirm button's full name for a screen reader. */
  confirmAriaLabel: string;
  /** Resolves when removed; a throw keeps the question open. */
  onConfirm: () => Promise<void>;
}

export interface ConnectorFootProps {
  text: ReactNode;
  /** Buttons at the end of the row, before Disconnect. */
  actions?: ReactNode;
  /** Disconnect, with the inline Keep / Disconnect question. */
  remove?: ConnectorRemove;
  /**
   * foot: the last row of the details, under a hairline, Disconnect outlined. head: the first row of one account in
   * the details, no hairline, Disconnect quiet. Default foot.
   */
  placement?: 'foot' | 'head';
}

/** A row of the details: a status text, the actions, and Disconnect that asks first, in place. */
export function ConnectorFoot({ text, actions, remove, placement = 'foot' }: ConnectorFootProps): ReactElement {
  const [asking, setAsking] = useState(false);
  const [working, setWorking] = useState(false);
  const confirm = (): void => {
    if (remove === undefined || working) return;
    setWorking(true);
    remove.onConfirm().then(
      () => {
        setWorking(false);
        setAsking(false);
      },
      () => setWorking(false),
    );
  };
  const onKeyDown = (event: KeyboardEvent<HTMLElement>): void => {
    if (event.key !== 'Escape' || working) return;
    event.stopPropagation();
    setAsking(false);
  };
  return (
    <div className={placement === 'head' ? styles.head : styles.foot}>
      <Swap swapKey={asking ? 'ask' : 'idle'} className={styles.footSwap}>
        {asking && remove !== undefined ? (
          <div onKeyDown={onKeyDown}>
            <div className={styles.footRow}>
              <span className={cx(styles.footText, styles.confirmText)}>{remove.question}</span>
              <span className={styles.footActions}>
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  className={cx(styles.action, styles.keep)}
                  disabled={working}
                  onClick={() => setAsking(false)}
                >
                  {remove.keepLabel}
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="danger"
                  className={styles.action}
                  aria-label={remove.confirmAriaLabel}
                  loading={working}
                  onClick={confirm}
                  // The question replaced the button that asked it, so focus moves to its answer.
                  autoFocus
                >
                  {remove.label}
                </Button>
              </span>
            </div>
            {remove.note === undefined ? null : <p className={styles.footNote}>{remove.note}</p>}
          </div>
        ) : (
          <div className={styles.footRow}>
            <span className={styles.footText}>{text}</span>
            <span className={styles.footActions}>
              {actions}
              {remove === undefined ? null : (
                <Button
                  type="button"
                  size="sm"
                  variant={placement === 'head' ? 'ghost' : 'secondary'}
                  className={styles.action}
                  onClick={() => setAsking(true)}
                >
                  {remove.label}
                </Button>
              )}
            </span>
          </div>
        )}
      </Swap>
    </div>
  );
}
