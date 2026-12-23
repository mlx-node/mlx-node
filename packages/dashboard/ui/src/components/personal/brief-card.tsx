import { type ReactElement, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { fill } from '../../lib/chat-strings';
import { useTimes } from '../../lib/personal/times';
import type { PersonalMessage, PersonalSource } from '../../lib/personal/types';
import { RunSheet, type SheetRun } from '../../pages/personal/activity/run-sheet';
import { jobAddress } from '../../pages/personal/addresses';
import { CatchUp } from '../arc-x/catch-up/catch-up';
import { MessageButtons } from './message-buttons';
import styles from './message-card.module.css';
import { ReportText } from './report-text';
import { shortMoment } from './short-moment';
import { THREAD } from './thread-strings';
import { useMessageAnswer } from './use-message-answer';
import { useReportOpen } from './use-report-open';

/** The sources of the brief and of its points, each page once. */
function sourcesOf({ sources, points }: PersonalMessage): PersonalSource[] {
  const seen = new Set<string>();
  const all = [...sources, ...points.flatMap(({ source }) => (source === null ? [] : [source]))];
  return all.filter(({ title, url }) => {
    const key = url ?? title;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

/** The brief of a morning. Its text is only a count: the points are what it says. */
export function BriefCard({ message }: { message: PersonalMessage }): ReactElement {
  const navigate = useNavigate();
  const times = useTimes();
  const { shown, answers } = useMessageAnswer(message);
  const [isOpen, setIsOpen] = useReportOpen(message.id);
  const sources = useMemo(() => sourcesOf(shown), [shown]);
  const [run, setRun] = useState<SheetRun | null>(null);
  const points = shown.points.map(({ text, actBy, jobId, runId = null }) => ({
    text,
    when: actBy === null ? null : fill(THREAD.card.actBy, { when: shortMoment(actBy, times) }),
    // The run has what it wrote and where it read that; its routine only says that it runs.
    onOpen:
      runId !== null
        ? () => setRun({ id: runId, title: text })
        : jobId !== null
          ? () => void navigate(jobAddress(jobId))
          : undefined,
  }));
  return (
    <div className={styles.brief} data-state={shown.state}>
      <CatchUp
        title={THREAD.brief.title}
        at={shown.at}
        atText={`${times.dayLine(shown.at)} · ${times.clock(shown.at)}`}
        points={points}
        quietText={shown.text === '' ? THREAD.brief.quiet : shown.text}
        report={shown.hasReport ? <ReportText messageId={shown.id} /> : undefined}
        reportLabel={THREAD.brief.report}
        reportOpen={isOpen}
        onReportOpenChange={setIsOpen}
        sources={sources}
        actions={<MessageButtons message={shown} answers={answers} />}
      />
      {answers.error === null ? null : (
        <p role="alert" className={styles.error}>
          {answers.error}
        </p>
      )}
      <RunSheet run={run} onClose={() => setRun(null)} />
    </div>
  );
}
