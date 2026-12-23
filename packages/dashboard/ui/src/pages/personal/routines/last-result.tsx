import type { ReactElement } from 'react';
import { useNavigate } from 'react-router-dom';

import { capital, pastText } from '../../../components/arc-x/agent-routines/routine-words';
import { Disclosure } from '../../../components/arc-x/disclosure/disclosure';
import { Placeholder } from '../../../components/arc-x/placeholder/placeholder';
import { SourceCards } from '../../../components/arc-x/source-cards/source-cards';
import { Button } from '../../../components/arc/button/button';
import { MessageWords } from '../../../components/personal/report-text';
import { fill } from '../../../lib/chat-strings';
import { personalProblem } from '../../../lib/personal/api';
import { useMessage } from '../../../lib/personal/lists';
import { PERSONAL } from '../../../lib/personal/personal-strings';
import { useTimes } from '../../../lib/personal/times';
import { wallOf } from '../../../lib/personal/wall-time';
import { messageAddress } from '../addresses';
import { LoadProblem } from '../live-list';
import { ROUTINES_PAGE } from './routines-strings';

const WORDS = ROUTINES_PAGE.result;

/** The last thing a job said, with its report and its sources. */
export function LastResult({ messageId }: { messageId: string }): ReactElement | null {
  const live = useMessage(messageId);
  const times = useTimes();
  const wall = wallOf(times.zone);
  const navigate = useNavigate();
  const message = live.data;
  if (message === null) {
    if (live.error === null) {
      return (
        <div className="grid gap-2" role="status" aria-label={WORDS.loading}>
          <Placeholder width="70%" />
          <Placeholder width="46%" />
        </div>
      );
    }
    return personalProblem(live.error) === 'gone' ? null : <LoadProblem live={live} title={PERSONAL.load.message} />;
  }
  return (
    <div className="grid justify-items-start gap-3">
      <div>
        {message.text === '' ? null : <MessageWords text={message.text} />}
        <p className="mt-1 text-caption text-secondary">
          {capital(pastText(wall.shown(message.at), wall.shown(times.now)))}
        </p>
      </div>
      {message.question === null || message.state === 'done' ? null : (
        <p>{fill(WORDS.question, { question: message.question })}</p>
      )}
      {message.report === null ? null : (
        <Disclosure className="w-full" title={WORDS.report}>
          <MessageWords text={message.report} />
        </Disclosure>
      )}
      {message.sources.length === 0 ? null : <SourceCards className="w-full" sources={message.sources} />}
      <Button type="button" size="sm" variant="secondary" onClick={() => void navigate(messageAddress(message.id))}>
        {WORDS.open}
      </Button>
    </div>
  );
}
