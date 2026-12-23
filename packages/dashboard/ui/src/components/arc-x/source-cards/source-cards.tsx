// Adapted from the Arc Pro component source-cards (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { ChevronDown, FileText, Globe } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useId, useState, type CSSProperties, type ReactElement } from 'react';

import { cn } from '../../../lib/cn';
import { formatCountNoun } from '../../../lib/format';
import { hostLabel, originOf } from '../../../lib/web-address';
import { LINK_ACTIONS } from '../../../lib/web-view';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { SiteMark } from '../site-mark/site-mark';
import { SwapText } from '../swap-text/swap-text';
import styles from './source-cards.module.css';

export interface CardSource {
  title: string;
  /** Null for a source that is no page: a note, a file name. */
  url: string | null;
}

export interface SourceCardsProps {
  /** In the order they were used. None: nothing is drawn. */
  sources: readonly CardSource[];
  /** Cards before the rest folds into a count. One card more than this still shows. Default 3. */
  max?: number;
  /** The list's name for a screen reader. Default "Sources". */
  label?: string;
  /** No line with the number of sources above the cards. */
  bare?: boolean;
  open?: boolean;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  className?: string;
}

const HERE = 'On this computer';
const STACK_MARKS = 3;
const INSTANT = { duration: 0 } as const;

interface Card {
  key: string;
  title: string;
  /** Null when it is no web page: the card is then no link. */
  href: string | null;
  host: string;
}

function cardOf(source: CardSource, index: number): Card {
  const origin = source.url === null ? null : originOf(source.url);
  const isPage = origin !== null && (origin.startsWith('https://') || origin.startsWith('http://'));
  if (source.url === null || !isPage)
    return { key: `${String(index)}:${source.title}`, title: source.title, href: null, host: HERE };
  const full = hostLabel(source.url);
  const host = full.startsWith('www.') ? full.slice('www.'.length) : full;
  return { key: `${String(index)}:${source.url}`, title: source.title.trim() || host, href: source.url, host };
}

function Mark({ card }: { card: Card }): ReactElement {
  if (card.href !== null) return <SiteMark host={card.host} />;
  return <FileText className={styles.fileMark} size={14} strokeWidth={1.75} aria-hidden="true" />;
}

function SourceCard({ card }: { card: Card }): ReactElement {
  const body = (
    <>
      <span className={styles.cardTop}>
        <Mark card={card} />
        <span className={styles.host}>
          <bdi dir="ltr">{card.host}</bdi>
        </span>
      </span>
      <span className={styles.cardTitle}>{card.title}</span>
    </>
  );
  if (card.href === null)
    return (
      <span className={styles.card} title={card.title}>
        {body}
      </span>
    );
  return (
    <a
      {...LINK_ACTIONS}
      className={cn(styles.card, styles.link)}
      href={card.href}
      title={card.href}
      aria-label={`${card.title}, ${card.host}`}
      target="_blank"
      rel="noreferrer"
    >
      {body}
    </a>
  );
}

function Rest(props: { cards: readonly Card[]; columns: CSSProperties; label: string }): ReactElement {
  return (
    <ul className={cn(styles.grid, styles.rest)} style={props.columns} aria-label={props.label}>
      {props.cards.map((card, index) => (
        <li
          key={card.key}
          className={cn(styles.slot, styles.enter)}
          style={{ '--step': Math.min(index, motionX.reveal.maxSteps - 1) } as CSSProperties}
        >
          <SourceCard card={card} />
        </li>
      ))}
    </ul>
  );
}

/**
 * What a message was made from: one card for each source with its site and title, and a last card with the number of
 * the others, which opens them below. A mark is the site's first letter; nothing is loaded from the site.
 */
export function SourceCards({
  sources,
  max = 3,
  label = 'Sources',
  bare = false,
  open: openProp,
  defaultOpen = false,
  onOpenChange,
  className,
}: SourceCardsProps): ReactElement | null {
  const still = useStaticMotion();
  const restId = useId();
  const [ownOpen, setOwnOpen] = useState(defaultOpen);
  const open = openProp ?? ownOpen;
  if (sources.length === 0) return null;

  const cards = sources.map(cardOf);
  const shown = Math.max(1, max);
  // The count takes the room of one card, so it never stands for a single card.
  const isFolded = cards.length > shown + 1;
  const first = isFolded ? cards.slice(0, shown) : cards;
  const rest = isFolded ? cards.slice(shown) : [];
  const columns = { '--sc-cols': Math.max(2, Math.min(cards.length, shown + 1)) } as CSSProperties;

  const toggle = (): void => {
    if (openProp === undefined) setOwnOpen(!open);
    onOpenChange?.(!open);
  };

  return (
    <div className={cn(styles.root, className)}>
      {bare ? null : (
        <p className={styles.count}>
          <Globe size={14} strokeWidth={1.75} aria-hidden="true" />
          {formatCountNoun(cards.length, 'source', 'sources')}
        </p>
      )}
      <ul className={styles.grid} style={columns} aria-label={label}>
        {first.map((card) => (
          <li key={card.key} className={styles.slot}>
            <SourceCard card={card} />
          </li>
        ))}
        {isFolded ? (
          <li className={styles.slot}>
            <button
              type="button"
              className={cn(styles.card, styles.link, styles.stack)}
              aria-expanded={open}
              aria-controls={restId}
              onClick={toggle}
            >
              <span className={styles.stackTop} aria-hidden="true">
                <span className={styles.stackMarks}>
                  {rest.slice(0, STACK_MARKS).map((card, index) => (
                    <span key={card.key} className={styles.stackMark} style={{ zIndex: STACK_MARKS - index }}>
                      <Mark card={card} />
                    </span>
                  ))}
                </span>
                <ChevronDown className={styles.chevron} size={14} strokeWidth={1.75} />
              </span>
              <span className={styles.stackText}>
                <span className={styles.stackCount}>
                  <SwapText text={open ? 'Show fewer' : `${String(rest.length)} more`} />
                </span>
                <span className={styles.stackHosts}>{[...new Set(rest.map((card) => card.host))].join(', ')}</span>
              </span>
            </button>
          </li>
        ) : null}
      </ul>
      {isFolded ? (
        <div id={restId}>
          <AnimatePresence initial={false}>
            {open ? (
              <motion.div
                key="rest"
                className={styles.restClip}
                initial={still ? false : { height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={
                  still ? INSTANT : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } }
                }
              >
                <Rest cards={rest} columns={columns} label={`More ${label.toLowerCase()}`} />
              </motion.div>
            ) : null}
          </AnimatePresence>
        </div>
      ) : null}
    </div>
  );
}
