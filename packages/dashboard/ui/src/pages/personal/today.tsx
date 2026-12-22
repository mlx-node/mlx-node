import { CalendarClock, ChevronRight, CircleAlert, Eye, MessageCircle, Newspaper, PencilLine } from 'lucide-react';
import { type ReactElement, type ReactNode, useId, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { dayInWords, partsOf } from '../../../../src/personal/zone-time.js';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Button } from '../../components/arc/button/button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { ProposalCard } from '../../components/personal/proposal-card';
import { shortMoment } from '../../components/personal/short-moment';
import { THREAD } from '../../components/personal/thread-strings';
import { fill } from '../../lib/chat-strings';
import { useToday } from '../../lib/personal/lists';
import { problemWords } from '../../lib/personal/problem-words';
import { useTimes } from '../../lib/personal/times';
import type { ComingItem, NeedItem, PersonalMessage, PersonalToday } from '../../lib/personal/types';
import { markDone } from '../../lib/personal/writes';
import { toast } from '../../lib/toast';
import { jobAddress, MONITORS, PERSONAL_SETTINGS } from './addresses';
import { LiveList } from './live-list';
import styles from './today.module.css';

const WORDS = THREAD.today;
const ICON = { size: 14, strokeWidth: 1.75 } as const;

const NEED_ICONS: Record<NeedItem['kind'], ReactElement> = {
  draft: <CalendarClock {...ICON} />,
  change: <PencilLine {...ICON} />,
  message: <MessageCircle {...ICON} />,
  problem: <CircleAlert {...ICON} />,
};

function Section(props: { title: string; end?: ReactNode; children: ReactNode }): ReactElement {
  const id = useId();
  return (
    <section className={styles.section} aria-labelledby={id}>
      <header className={styles.heading}>
        <h3 id={id}>{props.title}</h3>
        {props.end === undefined ? null : <span className={styles.end}>{props.end}</span>}
      </header>
      {props.children}
    </section>
  );
}

function Row(props: {
  icon: ReactNode;
  text: string;
  detail?: string;
  tone?: 'danger';
  isWrapped?: boolean;
  onOpen: () => void;
}): ReactElement {
  return (
    <button type="button" className={styles.row} onClick={props.onOpen}>
      <span className={styles.icon} data-tone={props.tone} aria-hidden="true">
        {props.icon}
      </span>
      <span className={styles.text}>
        <span className={props.isWrapped === true ? styles.lines : styles.line}>{props.text}</span>
        {props.detail === undefined || props.detail === '' ? null : (
          <span className={styles.detail} title={props.detail}>
            {props.detail}
          </span>
        )}
      </span>
      <ChevronRight className={styles.go} size={14} strokeWidth={1.75} aria-hidden="true" />
    </button>
  );
}

function Brief({ brief, onOpen }: { brief: PersonalMessage; onOpen: () => void }): ReactElement {
  const times = useTimes();
  return (
    <Section title={WORDS.brief} end={times.clock(brief.at)}>
      {brief.points.length === 0 ? (
        <Row icon={<Newspaper {...ICON} />} text={brief.text} isWrapped onOpen={onOpen} />
      ) : (
        <ol className={styles.rows}>
          {brief.points.map(({ text, actBy }, index) => (
            <li key={index}>
              <Row
                icon={index + 1}
                text={text}
                detail={actBy === null ? undefined : fill(THREAD.card.actBy, { when: shortMoment(actBy, times) })}
                isWrapped
                onOpen={onOpen}
              />
            </li>
          ))}
        </ol>
      )}
    </Section>
  );
}

const isSettled = ({ brief, needs, comingUp, watching }: PersonalToday): boolean =>
  brief === null && needs.length + comingUp.length + watching.count === 0;

/** What needs the user today, what comes next and what is watched. Each row opens what it is about. */
export function Today({
  isDocked,
  onOpenMessage,
}: {
  /** As a rail it names itself; the sheet has a title of its own. */
  isDocked: boolean;
  /** Goes to a message in the thread. */
  onOpenMessage: (id: string) => void;
}): ReactElement {
  const navigate = useNavigate();
  const live = useToday();
  const times = useTimes();
  const today = times.date(times.now);
  const [plan, setPlan] = useState<{ jobId: string; kind: 'draft' | 'change' } | null>(null);
  const [isPlanOpen, setPlanOpen] = useState(false);
  const [isClearing, setClearing] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const opener = useRef<HTMLElement | null>(null);

  const openNeed = ({ kind, jobId, messageId }: NeedItem): void => {
    if (messageId !== null) onOpenMessage(messageId);
    else if (jobId === null) return;
    else if (kind === 'problem') void navigate(jobAddress(jobId));
    else {
      opener.current = document.activeElement as HTMLElement | null;
      setPlan({ jobId, kind: kind === 'change' ? 'change' : 'draft' });
      setPlanOpen(true);
    }
  };
  const clearAll = (ids: readonly string[]): void => {
    setClearing(true);
    markDone(ids)
      .catch((error: unknown) => toast.error(problemWords(error)))
      .finally(() => setClearing(false));
  };
  const openComing = ({ jobId }: ComingItem): void =>
    void navigate(jobId === null ? PERSONAL_SETTINGS : jobAddress(jobId));

  return (
    <div ref={root} tabIndex={-1} className={styles.root} data-in-sheet={isDocked ? undefined : ''}>
      {isDocked ? (
        <header className={styles.top}>
          <h2 className={styles.title}>{WORDS.title}</h2>
          <p className={styles.day}>{dayInWords(today, partsOf(today).year)}</p>
        </header>
      ) : null}
      <LiveList
        live={live}
        isEmpty={isSettled}
        empty={WORDS.empty}
        placeholder={
          <div className={styles.loading}>
            <Placeholder width="40%" />
            <Placeholder height="2.5rem" radius="control" />
            <Placeholder height="2.5rem" radius="control" />
            <Placeholder width="40%" />
            <Placeholder height="2.5rem" radius="control" />
          </div>
        }
      >
        {({ brief, needs, comingUp, watching }) => {
          const open = needs.flatMap(({ messageId }) => (messageId === null ? [] : [messageId]));
          return (
            <div className={styles.sections}>
              {brief === null ? null : <Brief brief={brief} onOpen={() => onOpenMessage(brief.id)} />}
              {needs.length === 0 ? null : (
                <Section title={WORDS.needs} end={needs.length}>
                  <ul className={styles.rows}>
                    {needs.map((need) => (
                      <li key={need.id}>
                        <Row
                          icon={NEED_ICONS[need.kind]}
                          tone={need.kind === 'problem' ? 'danger' : undefined}
                          text={need.title}
                          detail={need.detail === need.title ? undefined : need.detail}
                          onOpen={() => openNeed(need)}
                        />
                      </li>
                    ))}
                  </ul>
                  {open.length < 2 ? null : (
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      className={styles.all}
                      loading={isClearing}
                      onClick={() => clearAll(open)}
                    >
                      {WORDS.allDone}
                    </Button>
                  )}
                </Section>
              )}
              {comingUp.length === 0 ? null : (
                <Section title={WORDS.comingUp}>
                  <ul className={styles.times}>
                    {comingUp.map((item) => (
                      <li key={`${item.kind} ${String(item.jobId)} ${item.at}`}>
                        <button type="button" className={styles.coming} onClick={() => openComing(item)}>
                          <time className={styles.time} dateTime={new Date(item.at).toISOString()}>
                            {shortMoment(item.at, times)}
                          </time>
                          <span className={styles.line}>{item.title}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </Section>
              )}
              {watching.count === 0 ? null : (
                <Section title={WORDS.watching}>
                  <Row
                    icon={<Eye {...ICON} />}
                    text={watching.count === 1 ? WORDS.watchingOne : fill(WORDS.watchingMany, { n: watching.count })}
                    detail={[
                      watching.checkedAt === null
                        ? WORDS.notLooked
                        : fill(WORDS.looked, { when: times.ago(watching.checkedAt) }),
                      ...(watching.changedAt === null
                        ? []
                        : [fill(WORDS.changed, { when: times.ago(watching.changedAt) })]),
                    ].join(' · ')}
                    onOpen={() => void navigate(MONITORS)}
                  />
                </Section>
              )}
            </div>
          );
        }}
      </LiveList>
      <Dialog open={isPlanOpen} onOpenChange={setPlanOpen}>
        {plan === null ? null : (
          <DialogContent
            title={WORDS.plan[plan.kind]}
            aria-describedby={undefined}
            onCloseAutoFocus={(event) => {
              event.preventDefault();
              // The row of an answered plan is gone.
              const back = opener.current?.isConnected === true ? opener.current : root.current;
              back?.focus({ preventScroll: true });
            }}
          >
            <ProposalCard jobId={plan.jobId} />
          </DialogContent>
        )}
      </Dialog>
    </div>
  );
}
