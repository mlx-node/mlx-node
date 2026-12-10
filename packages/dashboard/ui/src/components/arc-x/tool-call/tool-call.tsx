import { ChevronRight } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import {
  Children,
  createContext,
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { cn } from '../../../lib/cn';
import { formatClock, formatDuration } from '../../../lib/format';
import { motionTokens } from '../../arc/motion-tokens';
import { CodePanel } from '../code-panel/code-panel';
import { LiveLabel } from '../live-label/live-label';
import { MiddleText } from '../middle-text/middle-text';
import { MorphLoader } from '../morph-loader/morph-loader';
import type { LoaderStatus } from '../morph-loader/shapes';
import { motionX } from '../motion/motion';
import { MotionGate } from '../motion/use-entrance';
import { useStaticMotion } from '../motion/use-static-motion';
import { RowLookContext } from '../row-look';
import { SwapText } from '../swap-text/swap-text';
import styles from './tool-call.module.css';

export type ToolStatus = 'pending' | 'running' | 'done' | 'failed' | 'other';

export interface ToolCallProps {
  name: string;
  /** Plain-words summary; not rendered when empty or equal to name. */
  title?: string;
  /** The whole text `title` was cut from: the row's hover text, and what a middle cut draws. */
  titleFull?: string;
  /** 'middle': a settled row draws `titleFull` cut in the middle by its width; a live one keeps the end cut. Default 'end'. */
  titleCut?: 'end' | 'middle';
  status: ToolStatus;
  /** Shown instead of the glyph's default word for 'other' ("not finished"). */
  statusText?: string;
  durationMs?: number | null;
  ts?: number;
  input?: string;
  output?: string;
  truncated?: boolean;
  /** Default: status === 'failed'. */
  defaultOpen?: boolean;
  /** Opens the row each time it turns true (the person may close it again); never closes it. Moves no focus. */
  openNow?: boolean;
  /** Only read when status === 'running': the session is live and the body is fresh. The ring turns and the title shimmers. Default false. */
  live?: boolean;
  /** 14 px, before the name. */
  icon?: ReactNode;
  /** 'code' (default): the name in the code font; 'word': in the body font. */
  nameStyle?: 'code' | 'word';
  /** First part of the meta, before the status word and the duration. */
  detail?: string;
  /** Replaces the Input / Output fields; the row opens when it is set. */
  body?: ReactNode;
  /** Controls on the row itself, before the meta, shown while the row is closed too. Their clicks never toggle the row. */
  aside?: ReactNode;
}

export interface ToolCallGroupProps {
  /** ToolCall elements. Children 9+ sit in a closed MotionGate: same words and glyphs, no shimmer. */
  children: ReactNode;
  count: number;
  failed: number;
  running: number;
  /** Default true. */
  defaultOpen?: boolean;
  /** With running > 0: the label "Using {count} tools" shimmers. Default false. */
  live?: boolean;
  /** The distinct marks of its tools, in first-use order: the head draws the first four and `+n`. */
  marks?: ReadonlyArray<{ key: string; icon: ReactNode }>;
  /**
   * Given, the host follows the group live. True while it is the tail of a running turn; when it turns false with the
   * group open, nothing failed or asking and nothing in it touched, the group folds after `AUTO_FOLD_MS` unless it then
   * holds focus. A failure or an open request opens a closed group.
   */
  active?: boolean;
  /** The calls' recorded time, after the failed count in the head; null: not shown. */
  totalMs?: number | null;
  /** One of its calls waits on an open request. */
  asking?: boolean;
  /** Changes when a jump lands on one of its calls: the group opens, in the same render, so the call is drawn. */
  openTick?: number;
}

const SHIMMER_CAP = 8;
const MAX_REVEAL_STEP = 7;
const INSTANT = { duration: 0 } as const;
const ROVING = 'data-tool-roving';
/** ms an open group waits, once it is no longer the live tail, before it folds. */
const AUTO_FOLD_MS = 450;
/** Marks the head's stack draws; the rest is `+n`. */
const STACK_MAX = 4;
const MARK_JOIN = { ...motionX.spring.morph, opacity: { duration: motionTokens.duration.fast } };

/** Inside a group: what a row tells it when the person opens or closes the row. */
const InGroup = createContext<{ touch: () => void } | null>(null);

const LOADER_STATUS: Record<Exclude<ToolStatus, 'other'>, LoaderStatus> = {
  pending: 'pending',
  running: 'loading',
  done: 'success',
  failed: 'error',
};

function statusWord(status: ToolStatus, statusText: string | undefined): string {
  if (status === 'other') return statusText !== undefined && statusText.length > 0 ? statusText : 'other';
  return status;
}

/** A height that opens on `spring` and clips while it closes; children unmount when the close is at rest. */
function Collapse({
  open,
  spring,
  id,
  className,
  children,
}: {
  open: boolean;
  spring: typeof motionX.spring.glide;
  id?: string;
  className?: string;
  children: ReactNode;
}): ReactElement | null {
  const staticMotion = useStaticMotion();
  const [mounted, setMounted] = useState(open);
  const [entered, setEntered] = useState(false);
  if (open && !mounted) {
    setMounted(true);
    setEntered(true);
  }
  if (!open && mounted && staticMotion) setMounted(false);
  if (!mounted) return null;
  return (
    <motion.div
      id={id}
      className={cn(styles.collapse, className)}
      initial={open && entered && !staticMotion ? { height: 0 } : false}
      animate={{ height: open ? 'auto' : 0 }}
      transition={staticMotion ? INSTANT : spring}
      onAnimationComplete={() => {
        if (!open) setMounted(false);
      }}
    >
      <div className={styles.collapseInner} data-enter={entered && open && !staticMotion ? '' : undefined}>
        {children}
      </div>
    </motion.div>
  );
}

/** One tool call: name, summary, time and a status glyph that morphs into a check or a cross; opens to its input and output. */
export function ToolCall(props: ToolCallProps): ReactElement {
  const group = useContext(InGroup);
  const inGroup = group !== null;
  const flush = useContext(RowLookContext) === 'flush';
  const bodyId = useId();
  const hasBody = props.body !== undefined || props.input !== undefined || props.output !== undefined;
  const [open, setOpen] = useState(props.defaultOpen ?? props.status === 'failed');
  const [openedNow, setOpenedNow] = useState(false);
  if (props.openNow === true && !openedNow) {
    setOpenedNow(true);
    setOpen(true);
  } else if (props.openNow !== true && openedNow) setOpenedNow(false);
  const liveRunning = props.live === true && props.status === 'running';
  const title = props.title !== undefined && props.title.length > 0 && props.title !== props.name ? props.title : null;
  const duration =
    props.durationMs !== undefined && props.durationMs !== null ? formatDuration(props.durationMs) : null;
  const word = statusWord(props.status, props.statusText);
  const shownWord = props.status === 'done' || liveRunning ? null : word;
  const detail = props.detail !== undefined && props.detail !== '' ? props.detail : null;
  const meta = [detail, shownWord, duration].filter((part): part is string => part !== null).join(' · ');
  const clock = props.ts !== undefined && props.ts > 0 ? formatClock(props.ts, true) : undefined;
  const hasAside = props.aside !== undefined && props.aside !== null && props.aside !== false;
  const full = props.titleFull !== undefined && props.titleFull !== '' ? props.titleFull : null;
  const hover = full === null ? clock : clock === undefined ? full : `${full}\n${clock}`;
  const middle = title !== null && full !== null && props.titleCut === 'middle' && !liveRunning;
  const accessible = [props.name, title, detail, word, duration]
    .filter((part): part is string => part !== null)
    .join(', ');

  const content = (
    <>
      {props.icon !== undefined || flush ? (
        <span className={styles.icon} aria-hidden="true">
          {props.icon}
        </span>
      ) : null}
      <span className={styles.name} data-style={props.nameStyle === 'word' ? 'word' : undefined}>
        {props.nameStyle === 'word' ? <SwapText text={props.name} /> : props.name}
      </span>
      <span className={styles.title}>
        {middle ? (
          <MiddleText text={full} />
        ) : title !== null ? (
          <LiveLabel active={liveRunning}>{title}</LiveLabel>
        ) : null}
      </span>
      {hasAside ? <span className={styles.aside}>{props.aside}</span> : null}
      <span className={styles.meta}>{meta.length > 0 ? <SwapText text={meta} /> : null}</span>
      <span className={styles.status} data-status={props.status}>
        {props.status === 'other' ? (
          <span className={styles.dash} aria-hidden="true" />
        ) : (
          <MorphLoader size={14} status={LOADER_STATUS[props.status]} spinning={liveRunning} />
        )}
        <span className={styles.srOnly}>{word}</span>
      </span>
      <span className={styles.chevron} aria-hidden="true">
        {hasBody ? <ChevronRight size={14} strokeWidth={1.75} /> : null}
      </span>
    </>
  );

  return (
    <div
      className={styles.row}
      data-status={props.status}
      data-state={open && hasBody ? 'open' : 'closed'}
      data-live={liveRunning ? '' : undefined}
      data-bare={inGroup ? undefined : ''}
      data-icon={props.icon !== undefined || flush ? '' : undefined}
      data-aside={hasAside ? '' : undefined}
      data-look={flush ? 'flush' : undefined}
    >
      {hasBody ? (
        <div className={styles.head}>
          <button
            type="button"
            className={styles.rowButton}
            aria-expanded={open}
            aria-controls={bodyId}
            aria-label={accessible}
            title={hover}
            tabIndex={inGroup ? -1 : 0}
            {...{ [ROVING]: '' }}
            onClick={() => {
              group?.touch();
              setOpen((value) => !value);
            }}
          />
          {content}
        </div>
      ) : (
        <div className={styles.head} title={hover}>
          {content}
        </div>
      )}
      {hasBody ? (
        <Collapse open={open} spring={motionX.spring.glide} id={bodyId}>
          <div className={styles.body}>
            {props.body !== undefined ? props.body : null}
            {props.body === undefined && props.input !== undefined ? (
              <div className={styles.field}>
                <span className={styles.fieldLabel}>Input</span>
                <CodePanel code={props.input} label="Input" wrap />
              </div>
            ) : null}
            {props.body === undefined && props.output !== undefined ? (
              <div className={styles.field}>
                <span className={styles.fieldLabel}>Output</span>
                <CodePanel
                  code={props.output}
                  label="Output"
                  maxLines={12}
                  wrap
                  className={props.status === 'failed' ? styles.failedOutput : undefined}
                />
              </div>
            ) : null}
            {props.truncated === true ? <p className={styles.note}>Long fields are truncated for display.</p> : null}
          </div>
        </Collapse>
      ) : null}
    </div>
  );
}

/** A captioned part of a row's body ("Command", "Output"), as the row's own input and output are shown. */
export function ToolCallField({ label, children }: { label: string; children: ReactNode }): ReactElement {
  return (
    <div className={styles.field}>
      <span className={styles.fieldLabel}>{label}</span>
      {children}
    </div>
  );
}

/** The head's stack of tool marks: up to four pills, then `+n`. A mark that joins a live group grows in. */
function MarkStack({
  marks,
  flush,
}: {
  marks: ReadonlyArray<{ key: string; icon: ReactNode }>;
  flush: boolean;
}): ReactElement {
  const staticMotion = useStaticMotion();
  const shown = marks.slice(0, STACK_MAX);
  const more = marks.length - shown.length;
  return (
    <span className={styles.stack} aria-hidden="true">
      <AnimatePresence initial={false}>
        {shown.map((mark, index) => (
          <motion.span
            key={mark.key}
            className={styles.stackItem}
            style={{ zIndex: index + 1 }}
            initial={staticMotion ? { opacity: 0 } : { opacity: 0, width: 0, marginLeft: 0 }}
            // In flush mode, -3 px centers the 20 px pill on the 14 px icon rail; in card mode it sits flush with
            // the toggle's inner padding. Each next pill overlaps by 1 px (its 2 px ring covers 3 px of the previous).
            animate={{ opacity: 1, width: 20, marginLeft: index === 0 ? (flush ? -3 : 0) : -1 }}
            transition={staticMotion ? INSTANT : MARK_JOIN}
          >
            {mark.icon}
          </motion.span>
        ))}
      </AnimatePresence>
      {more > 0 ? <span className={styles.stackMore}>{`+${more}`}</span> : null}
    </span>
  );
}

/** Consecutive tool calls in one card. One tab stop: arrows move between the header and the rows. */
export function ToolCallGroup(props: ToolCallGroupProps): ReactElement {
  const flush = useContext(RowLookContext) === 'flush';
  const [open, setOpen] = useState(props.defaultOpen ?? true);
  const [toggled, setToggled] = useState(false);
  const [touched, setTouched] = useState(false);
  const [active, setActive] = useState(0);
  const focusNext = useRef(false);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const listId = useId();
  const label = props.running > 0 ? `Using ${props.count} tools` : `Used ${props.count} tools`;
  const follows = props.active !== undefined;
  const asking = props.asking === true;

  const [wasActive, setWasActive] = useState(props.active === true);
  const [foldDue, setFoldDue] = useState(false);
  const openTick = props.openTick ?? 0;
  const [openedFor, setOpenedFor] = useState(0);
  if (openedFor !== openTick) {
    setOpenedFor(openTick);
    if (openTick !== 0) {
      if (!open) setOpen(true);
      if (foldDue) setFoldDue(false);
    }
  }
  // A failure or a new open request opens a closed group and cancels a fold that waits, so it never hides one.
  const [seen, setSeen] = useState({ failed: props.failed, asking });
  if (seen.failed !== props.failed || seen.asking !== asking) {
    setSeen({ failed: props.failed, asking });
    if ((follows && props.failed > seen.failed) || (asking && !seen.asking)) {
      if (!open) setOpen(true);
      if (foldDue) setFoldDue(false);
    }
  }
  if (follows && wasActive !== (props.active === true)) {
    setWasActive(props.active === true);
    setFoldDue(props.active !== true && open && !touched && props.failed === 0 && !asking);
  }
  const foldNow = foldDue && !touched && props.failed === 0 && !asking;
  useEffect(() => {
    if (!foldNow) return;
    const timer = setTimeout(() => {
      setFoldDue(false);
      // Focus in the group is a keyboard reader in it, and the fold would unmount a focused row.
      if (rootRef.current?.contains(document.activeElement) === true) return;
      setOpen(false);
    }, AUTO_FOLD_MS);
    return () => clearTimeout(timer);
  }, [foldNow]);
  const inGroup = useMemo(() => ({ touch: () => setTouched(true) }), []);

  const items = (): HTMLElement[] => {
    const root = rootRef.current;
    if (root === null) return [];
    return [...root.querySelectorAll<HTMLElement>(`[${ROVING}]`)].filter(
      (item) => item.closest('[data-tool-group]') === root,
    );
  };

  useLayoutEffect(() => {
    const all = items();
    if (all.length === 0) return;
    const index = Math.min(active, all.length - 1);
    all.forEach((item, i) => {
      item.tabIndex = i === index ? 0 : -1;
    });
    if (focusNext.current) {
      focusNext.current = false;
      all[index]?.focus();
    }
  });

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    const all = items();
    const current = all.indexOf(document.activeElement as HTMLElement);
    if (current === -1) return;
    let next = current;
    if (event.key === 'ArrowDown') next = Math.min(all.length - 1, current + 1);
    else if (event.key === 'ArrowUp') next = Math.max(0, current - 1);
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = all.length - 1;
    else return;
    event.preventDefault();
    focusNext.current = true;
    setActive(next);
  };

  const onFocus = (): void => {
    const index = items().indexOf(document.activeElement as HTMLElement);
    if (index !== -1 && index !== active) setActive(index);
  };

  const rows = Children.toArray(props.children);
  const marks = props.marks !== undefined && props.marks.length > 0 ? props.marks : null;
  const total = props.totalMs !== undefined && props.totalMs !== null ? formatDuration(props.totalMs) : null;

  return (
    <div
      ref={rootRef}
      className={styles.group}
      role="group"
      aria-label={`${props.count} tool calls, ${props.failed} failed`}
      data-state={open ? 'open' : 'closed'}
      data-look={flush ? 'flush' : undefined}
      data-tool-group=""
      onKeyDown={onKeyDown}
      onFocus={onFocus}
    >
      <div className={styles.groupHeader}>
        <button
          type="button"
          className={styles.groupToggle}
          aria-expanded={open}
          aria-controls={listId}
          {...{ [ROVING]: '' }}
          onClick={() => {
            setOpen((value) => !value);
            setToggled(true);
            setTouched(true);
          }}
        >
          {marks !== null ? (
            <MarkStack marks={marks} flush={flush} />
          ) : flush ? (
            <span className={styles.stack} aria-hidden="true" />
          ) : null}
          <LiveLabel active={props.live === true && props.running > 0} className={styles.groupLabel}>
            {label}
          </LiveLabel>
          {flush ? (
            <span className={styles.groupMeta}>
              {props.failed > 0 ? <span className={styles.failedCount}>{`${props.failed} failed`}</span> : null}
              {props.failed > 0 && total !== null ? ' · ' : null}
              {total !== null ? <span className={styles.groupTotal}>{total}</span> : null}
            </span>
          ) : props.failed > 0 || total !== null ? (
            <>
              {' '}
              <span className={styles.groupMeta}>
                {props.failed > 0 ? <span className={styles.failedCount}>{`${props.failed} failed`}</span> : null}
                {props.failed > 0 && total !== null ? ' · ' : null}
                {total !== null ? <span className={styles.groupTotal}>{total}</span> : null}
              </span>
            </>
          ) : null}
          {flush ? <span className={styles.groupStatus} aria-hidden="true" /> : null}
          <ChevronRight className={styles.groupChevron} size={14} strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>
      <Collapse open={open} spring={motionX.spring.glide} id={listId} className={styles.listClip}>
        <InGroup.Provider value={inGroup}>
          <div className={styles.list}>
            {rows.map((row, index) => (
              <div
                key={index}
                className={styles.item}
                data-reveal={toggled ? '' : undefined}
                style={{ '--i': Math.min(index, MAX_REVEAL_STEP) } as CSSProperties}
              >
                <MotionGate open={index < SHIMMER_CAP}>{row}</MotionGate>
              </div>
            ))}
          </div>
        </InGroup.Provider>
      </Collapse>
    </div>
  );
}
