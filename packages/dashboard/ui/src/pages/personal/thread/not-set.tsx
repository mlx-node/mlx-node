import { CalendarX2 } from 'lucide-react';
import { type ReactElement, useState } from 'react';

import { emptyRoutineDraft } from '../../../components/arc-x/agent-routines/routine-form';
import { EventRow } from '../../../components/arc-x/event-row/event-row';
import { Button } from '../../../components/arc/button/button';
import { Dialog, DialogContent } from '../../../components/arc/dialog/dialog';
import { THREAD } from '../../../components/personal/thread-strings';
import { fill } from '../../../lib/chat-strings';
import { useTimes } from '../../../lib/personal/times';
import type { PersonalJob } from '../../../lib/personal/types';
import { wallOf } from '../../../lib/personal/wall-time';
import { toast } from '../../../lib/toast';
import { JobForm } from '../routines/job-form';

const WORDS = THREAD.notSet;

/**
 * The user asked for a reminder or a note, and the answer made none: it says so, with the form and the user's words.
 * `onClose`: the form is closed, and the row goes away once something was set.
 */
export function NotSet({ text, onClose }: { text: string; onClose: () => void }): ReactElement {
  const times = useTimes();
  const [isOpen, setOpen] = useState(false);
  const done = (job: PersonalJob): void => {
    setOpen(false);
    toast.success(job.nextAt === null ? WORDS.doneSoon : fill(WORDS.done, { when: times.moment(job.nextAt) }));
  };
  return (
    <>
      <EventRow
        icon={<CalendarX2 size={14} strokeWidth={1.75} />}
        label={WORDS.title}
        text=""
        detail={WORDS.description}
        tone="warning"
        action={
          <Button type="button" size="sm" variant="secondary" onClick={() => setOpen(true)}>
            {WORDS.action}
          </Button>
        }
      />
      <Dialog open={isOpen} onOpenChange={setOpen}>
        <DialogContent
          title={WORDS.form}
          aria-describedby={undefined}
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            onClose();
          }}
        >
          <JobForm
            job={null}
            start={{ ...emptyRoutineDraft('reminder', wallOf(times.zone).shown(times.now)), title: text }}
            onDone={done}
            onCancel={() => setOpen(false)}
          />
        </DialogContent>
      </Dialog>
    </>
  );
}
