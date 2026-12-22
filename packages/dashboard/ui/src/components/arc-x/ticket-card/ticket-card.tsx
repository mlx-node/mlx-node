// Adapted from the Arc Pro component ticket-tear (not MIT); see components/arc/PROVENANCE.md.
import { BedDouble, CalendarDays, Ticket, Utensils, type LucideIcon } from 'lucide-react';
import { useContext, useId, type ReactElement } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { CopyButton } from '../../arc/copy-button/copy-button';
import { KeyValue, type KeyValueItem } from '../key-value/key-value';
import { InPanel } from '../panel/panel';
import { WayIcon } from '../way-icon/way-icon';
import { isWay } from '../way-icon/ways';
import styles from './ticket-card.module.css';

export type TicketKind = keyof typeof CHAT.genui.tickets;

export interface TicketCardProps {
  kind: TicketKind;
  title: string;
  time?: string;
  /** The booking code, with a copy button. */
  code?: string;
  items: readonly KeyValueItem[];
}

const ICONS: Readonly<Partial<Record<TicketKind, LucideIcon>>> = {
  hotel: BedDouble,
  event: CalendarDays,
  food: Utensils,
};

/** A booking on a ticket: what it is for, then, under the dotted line between two notches, its code and its facts. */
export function TicketCard({ kind, title, time, code, items }: TicketCardProps): ReactElement {
  const titleId = useId();
  const inPanel = useContext(InPanel);
  const Icon = ICONS[kind] ?? Ticket;
  const more = code !== undefined || items.length > 0;
  return (
    <section
      className={styles.root}
      data-inset={inPanel ? '' : undefined}
      data-more={more ? '' : undefined}
      aria-labelledby={titleId}
    >
      <div className={styles.head}>
        <span className={styles.icon} role="img" aria-label={CHAT.genui.tickets[kind]}>
          {isWay(kind) ? <WayIcon way={kind} size={16} /> : <Icon size={16} strokeWidth={1.75} aria-hidden="true" />}
        </span>
        <div className={styles.words}>
          <h4 id={titleId} className={styles.title}>
            {title}
          </h4>
          {time === undefined ? null : <span className={styles.time}>{time}</span>}
        </div>
      </div>
      {more ? (
        <>
          <span className={styles.tear} aria-hidden="true" />
          <div className={styles.stub}>
            {code === undefined ? null : (
              <div className={styles.code}>
                <span className={styles.codeText}>{code}</span>
                <CopyButton value={code} label={CHAT.genui.copyTicket} iconOnly variant="plain" />
              </div>
            )}
            {items.length === 0 ? null : <KeyValue className={styles.facts} items={items} layout="rows" wrap />}
          </div>
        </>
      ) : null}
    </section>
  );
}
