// Adapted from the Arc Pro component catch-up (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Check, ChevronDown, Clock } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useId, useLayoutEffect, useRef, useState, type CSSProperties, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import { formatClock, formatDayLong } from '../../../lib/format';
import { splitWhitespace } from '../../../lib/text-scan';
import { Button } from '../../arc/button/button';
import { LiveLabel } from '../live-label/live-label';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { SourceCards, type CardSource } from '../source-cards/source-cards';
import styles from './catch-up.module.css';

export interface CatchUpPoint {
  /** What: one sentence. Plain text, or rendered Markdown. */
  text: ReactNode;
  /** By when, under it: "By 17:00". */
  when?: string | null;
  /** Makes the text a button, for what the point is about: its routine, its page. */
  onOpen?: () => void;
}

export interface CatchUpProps {
  title: string;
  /** When it was written, epoch ms. Null while there is none. */
  at: number | null;
  /** That time in words, for a page with a time zone of its own. Default: the day and the clock of this computer. */
  atText?: string;
  /** The one thing that matters most, above the points. */
  lead?: ReactNode;
  /** Three are drawn; a button opens more. */
  points?: readonly CatchUpPoint[];
  /** Drawn with a check when there is no lead and no point. Default "Nothing needs you today." */
  quietText?: string;
  /** The long form. It is mounted only while it is open. */
  report?: ReactNode;
  /** The button that opens it. Default "Full brief". */
  reportLabel?: string;
  reportOpen?: boolean;
  onReportOpenChange?: (open: boolean) => void;
  sources?: readonly CardSource[];
  /** Source cards before the count. Default 3; 1 fits a narrow rail. */
  maxSources?: number;
  /** Buttons at the end of the foot: Done, Later. Not drawn while the brief is made. */
  actions?: ReactNode;
  /** The brief is being made: what happens now, "Reading your notes". The points are gray bars until it is null. */
  making?: string | null;
  /** It arrived while the page was open: its words come in once, in reading order. */
  fresh?: boolean;
  /** Default 3. */
  headingLevel?: 2 | 3;
  className?: string;
}

/** The points of a brief that nobody has to open. */
const MAX_POINTS = 3;
const INSTANT = { duration: 0 } as const;

/** How many steps of the entrance a text takes: one for each word, one for rendered Markdown. */
function stepsOf(text: ReactNode): number {
  return typeof text === 'string' ? splitWhitespace(text).length : 1;
}

/** A text whose words come in one after another from step `from` on. */
function Arriving({ text, from }: { text: ReactNode; from: number }): ReactElement {
  if (typeof text !== 'string')
    return (
      <span className={styles.block} style={{ '--word': from } as CSSProperties}>
        {text}
      </span>
    );
  return (
    <>
      {splitWhitespace(text).map((word, index) => (
        <span key={index} className={styles.word} style={{ '--word': from + index } as CSSProperties}>
          {index === 0 ? word : ` ${word}`}
        </span>
      ))}
    </>
  );
}

/** A box that springs to the height of what it holds. */
function Glide({ still, children }: { still: boolean; children: ReactNode }): ReactElement {
  const inner = useRef<HTMLDivElement>(null);
  const [height, setHeight] = useState(0);
  useLayoutEffect(() => {
    const node = inner.current;
    if (node === null) return;
    const read = (): void => setHeight(node.offsetHeight);
    read();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(read);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return (
    <motion.div
      className={styles.glide}
      initial={false}
      animate={{ height: still || height === 0 ? 'auto' : height }}
      transition={still ? INSTANT : motionX.spring.expand}
    >
      <div ref={inner}>{children}</div>
    </motion.div>
  );
}

function Bars(): ReactElement {
  return (
    <ol className={styles.points} aria-hidden="true">
      {Array.from({ length: MAX_POINTS }, (_, index) => (
        <li key={index} className={styles.point}>
          <span className={cn(styles.bar, styles.barMark)} />
          <span className={styles.bars}>
            <span className={styles.bar} />
            <span className={cn(styles.bar, styles.barShort)} />
          </span>
        </li>
      ))}
    </ol>
  );
}

/**
 * The brief: a title with its day, the one thing that matters most, at most three points with what and by when, the
 * report behind a button, and what it was made from. A day with nothing in it is a check and one line.
 */
export function CatchUp({
  title,
  at,
  atText,
  lead,
  points = [],
  quietText = 'Nothing needs you today.',
  report,
  reportLabel = 'Full brief',
  reportOpen: openProp,
  onReportOpenChange,
  sources = [],
  maxSources = 3,
  actions,
  making = null,
  fresh = false,
  headingLevel = 3,
  className,
}: CatchUpProps): ReactElement {
  const still = useStaticMotion();
  const titleId = useId();
  const reportId = useId();
  const [ownOpen, setOwnOpen] = useState(false);
  const Heading = headingLevel === 2 ? 'h2' : 'h3';
  const isMaking = making !== null;
  const hasReport = !isMaking && report !== undefined && report !== null;
  const open = hasReport && (openProp ?? ownOpen);
  const [isLong, setIsLong] = useState(false);
  const listId = useId();
  const rest = points.length - MAX_POINTS;
  const shown = isLong ? points : points.slice(0, MAX_POINTS);
  const hasActions = !isMaking && actions !== undefined && actions !== null;
  const hasLead = lead !== undefined && lead !== null && lead !== '';

  let step = 0;
  const arrive = (text: ReactNode): ReactNode => {
    if (!fresh || still) return text;
    const from = step;
    step += stepsOf(text);
    return <Arriving text={text} from={from} />;
  };
  /** The time comes in with its clock, as one step. */
  const arriveLine = (when: string): ReactElement => {
    const from = step;
    step += 1;
    const arrives = fresh && !still;
    return (
      <p
        className={cn(styles.when, arrives && styles.word)}
        style={arrives ? ({ '--word': from } as CSSProperties) : undefined}
      >
        <Clock size={12} strokeWidth={1.75} aria-hidden="true" />
        <span>{when}</span>
      </p>
    );
  };

  const toggle = (): void => {
    if (openProp === undefined) setOwnOpen(!open);
    onReportOpenChange?.(!open);
  };

  let body: ReactElement;
  if (isMaking) body = <Bars />;
  else if (!hasLead && shown.length === 0)
    body = (
      <p className={styles.quiet}>
        <Check className={styles.quietMark} size={16} strokeWidth={2} aria-hidden="true" />
        {quietText}
      </p>
    );
  else
    body = (
      <>
        {hasLead ? <div className={styles.lead}>{arrive(lead)}</div> : null}
        {shown.length > 0 ? (
          <ol id={listId} className={styles.points}>
            {shown.map((point, index) => (
              <li key={index} className={styles.point}>
                <span className={styles.number} aria-hidden="true">
                  {index + 1}
                </span>
                <div className={styles.pointBody}>
                  {point.onOpen === undefined ? (
                    <div dir="auto" className={styles.text}>
                      {arrive(point.text)}
                    </div>
                  ) : (
                    <button type="button" dir="auto" className={cn(styles.text, styles.open)} onClick={point.onOpen}>
                      {arrive(point.text)}
                    </button>
                  )}
                  {point.when === undefined || point.when === null || point.when === '' ? null : arriveLine(point.when)}
                </div>
              </li>
            ))}
          </ol>
        ) : null}
        {rest > 0 ? (
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className={styles.more}
            aria-expanded={isLong}
            aria-controls={listId}
            onClick={() => setIsLong(!isLong)}
          >
            {isLong ? 'Show fewer' : `${String(rest)} more`}
          </Button>
        ) : null}
      </>
    );

  return (
    <section
      className={cn(styles.root, className)}
      aria-labelledby={titleId}
      aria-busy={isMaking ? true : undefined}
      data-state={isMaking ? 'making' : 'ready'}
    >
      <header className={styles.header}>
        <Heading id={titleId} className={styles.title}>
          {title}
        </Heading>
        {isMaking ? (
          <LiveLabel as="p" active className={styles.date}>
            {making}
          </LiveLabel>
        ) : at === null ? null : (
          <p className={styles.date}>
            <time dateTime={new Date(at).toISOString()}>{atText ?? `${formatDayLong(at)} · ${formatClock(at)}`}</time>
          </p>
        )}
      </header>

      <Glide still={still}>
        <AnimatePresence initial={false}>
          <motion.div
            key={isMaking ? 'making' : 'ready'}
            className={styles.body}
            initial={still ? false : { opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={still ? INSTANT : motionX.swap.in}
          >
            {body}
          </motion.div>
        </AnimatePresence>
      </Glide>

      {hasReport ? (
        <div id={reportId}>
          <AnimatePresence initial={false}>
            {open ? (
              <motion.div
                key="report"
                className={styles.reportClip}
                role="region"
                aria-label={reportLabel}
                initial={still ? false : { height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={
                  still ? INSTANT : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } }
                }
              >
                <div className={styles.report}>{report}</div>
              </motion.div>
            ) : null}
          </AnimatePresence>
        </div>
      ) : null}

      {!isMaking && sources.length > 0 ? (
        <SourceCards sources={sources} max={maxSources} className={styles.sources} />
      ) : null}

      {hasReport || hasActions ? (
        <footer className={styles.footer}>
          {hasReport ? (
            <Button
              type="button"
              size="sm"
              variant="ghost"
              className={styles.toggle}
              aria-expanded={open}
              aria-controls={reportId}
              onClick={toggle}
            >
              {reportLabel}
              <ChevronDown
                className={styles.chevron}
                data-open={open || undefined}
                size={14}
                strokeWidth={1.75}
                aria-hidden="true"
              />
            </Button>
          ) : null}
          {hasActions ? <div className={styles.actions}>{actions}</div> : null}
        </footer>
      ) : null}
    </section>
  );
}
