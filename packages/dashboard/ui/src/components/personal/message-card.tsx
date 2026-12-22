import { ChevronDown, Clock } from 'lucide-react';
import { type ReactElement, type ReactNode, useId } from 'react';
import { Link } from 'react-router-dom';

import { fill } from '../../lib/chat-strings';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { useTimes } from '../../lib/personal/times';
import type { PersonalMessage } from '../../lib/personal/types';
import { jobAddress } from '../../pages/personal/addresses';
import { SourceCards } from '../arc-x/source-cards/source-cards';
import { Button } from '../arc/button/button';
import { BriefCard } from './brief-card';
import { MessageButtons } from './message-buttons';
import styles from './message-card.module.css';
import { MESSAGE_MARKS } from './personal-marks';
import { MessageWords, ReportText } from './report-text';
import { shortMoment } from './short-moment';
import { THREAD } from './thread-strings';
import { useMessageAnswer } from './use-message-answer';
import { useReportOpen } from './use-report-open';

const WORDS = THREAD.card;

/** "Monitor · GPU prices", the job behind a link while there is one. */
function CardTitle({ message }: { message: PersonalMessage }): ReactNode {
  const kind = PERSONAL.kinds[message.kind];
  if (message.title === '' || message.title === kind) return kind;
  return (
    <>
      {kind} ·{' '}
      {message.jobId === null || message.jobGone === true ? (
        message.title
      ) : (
        <Link className={styles.jobLink} to={jobAddress(message.jobId)}>
          {message.title}
        </Link>
      )}
    </>
  );
}

function PlainCard({ message }: { message: PersonalMessage }): ReactElement {
  const times = useTimes();
  const { shown, answers } = useMessageAnswer(message);
  const [isOpen, setIsOpen] = useReportOpen(message.id);
  const titleId = useId();
  const reportId = useId();
  const { question, actBy, sources, hasReport } = shown;
  const isOver = shown.state === 'done';
  return (
    <article className={styles.root} data-kind={shown.kind} data-state={shown.state} aria-labelledby={titleId}>
      <header className={styles.header}>
        <span className={styles.mark} aria-hidden="true">
          {MESSAGE_MARKS[shown.kind]}
        </span>
        <h3 id={titleId} className={styles.title}>
          <CardTitle message={shown} />
        </h3>
        <time className={styles.time} dateTime={new Date(shown.at).toISOString()} title={times.moment(shown.at)}>
          {times.clock(shown.at)}
        </time>
      </header>
      <div className={styles.body}>
        {shown.text === '' ? null : <MessageWords text={shown.text} />}
        {question === null ? null : (
          <p dir="auto" className={styles.question}>
            {question}
          </p>
        )}
        {actBy === null || isOver ? null : (
          <p className={styles.when}>
            <Clock size={12} strokeWidth={1.75} aria-hidden="true" />
            {fill(WORDS.actBy, { when: shortMoment(actBy, times) })}
          </p>
        )}
        {isOpen ? (
          <div id={reportId} role="region" aria-label={`${WORDS.report}: ${shown.title}`} className={styles.report}>
            <ReportText messageId={shown.id} />
          </div>
        ) : null}
        {sources.length === 0 ? null : <SourceCards sources={sources} bare />}
      </div>
      {answers.error === null ? null : (
        <p role="alert" className={styles.error}>
          {answers.error}
        </p>
      )}
      <footer className={styles.footer}>
        {hasReport ? (
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className={styles.toggle}
            aria-expanded={isOpen}
            aria-controls={isOpen ? reportId : undefined}
            onClick={() => setIsOpen(!isOpen)}
          >
            {isOpen ? WORDS.reportLess : WORDS.report}
            <ChevronDown className={styles.chevron} data-open={isOpen || undefined} size={14} aria-hidden="true" />
          </Button>
        ) : null}
        <MessageButtons message={shown} answers={answers} />
      </footer>
    </article>
  );
}

/** Something Personal said without being asked, at its place in the thread. */
export function MessageCard({ message }: { message: PersonalMessage }): ReactElement {
  return message.kind === 'brief' ? <BriefCard message={message} /> : <PlainCard message={message} />;
}
