import { CalendarX2, NotebookPen } from 'lucide-react';
import { type ReactElement, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { emptyRoutineDraft } from '../../../components/arc-x/agent-routines/routine-form';
import { DRAFT_LIMITS } from '../../../components/arc-x/agent-routines/routine-plan';
import { EventRow } from '../../../components/arc-x/event-row/event-row';
import { Button } from '../../../components/arc/button/button';
import { Dialog, DialogContent } from '../../../components/arc/dialog/dialog';
import { THREAD } from '../../../components/personal/thread-strings';
import { fill } from '../../../lib/chat-strings';
import { problemDetail } from '../../../lib/personal/problem-words';
import { useTimes } from '../../../lib/personal/times';
import { PERSONAL_LIMITS, type PersonalJob, type PersonalState } from '../../../lib/personal/types';
import { wallOf } from '../../../lib/personal/wall-time';
import { addNote } from '../../../lib/personal/writes';
import { splitWhitespace } from '../../../lib/text-scan';
import { toast } from '../../../lib/toast';
import { MEMORY_ADDRESS } from '../addresses';
import { draftNote } from '../memory/note-draft';
import { JobForm } from '../routines/job-form';

const WORDS = THREAD.notSet;

/** The first words of a message, in one line of at most `max` characters. */
function firstWords(text: string, max: number): string {
  const line = splitWhitespace(text).join(' ');
  if (line.length <= max) return line;
  const space = line.lastIndexOf(' ', max);
  // Chinese and Japanese have no spaces to cut at.
  if (space > max / 2) return line.slice(0, space);
  const isPairCut = line.codePointAt(max - 1)! > 0xffff;
  return line.slice(0, isPairCut ? max - 1 : max);
}

interface NotSetProps {
  /** What the user typed. */
  text: string;
  /** What they asked for. */
  wish: NonNullable<PersonalState['notSet']>['wish'];
  /** Something was saved or the form is closed. The row goes away once something was set. */
  onClose: () => void;
}

/** The user asked for a reminder or a note, and the answer made none: it says so, with a way to make it from their words. */
export function NotSet({ text, wish = 'reminder', onClose }: NotSetProps): ReactElement {
  const isNote = wish === 'note';
  const Icon = isNote ? NotebookPen : CalendarX2;
  return (
    <EventRow
      icon={<Icon size={14} strokeWidth={1.75} />}
      label={WORDS.title}
      text=""
      detail={WORDS.description}
      tone="warning"
      action={isNote ? <SaveNote text={text} onSaved={onClose} /> : <SetReminder text={text} onClose={onClose} />}
    />
  );
}

function SaveNote({ text, onSaved }: { text: string; onSaved: () => void }): ReactElement {
  const navigate = useNavigate();
  const [isSaving, setSaving] = useState(false);
  const save = (): void => {
    const note = splitWhitespace(text).join(' ');
    if (note.length > PERSONAL_LIMITS.noteText) {
      // Which part of it matters only the user knows.
      draftNote(note);
      void navigate(MEMORY_ADDRESS);
      return;
    }
    setSaving(true);
    addNote({ kind: 'fact', text: note }).then(
      () => {
        toast.success(WORDS.noteSaved, {
          action: { label: WORDS.openMemory, onClick: () => void navigate(MEMORY_ADDRESS) },
        });
        onSaved();
      },
      (error: unknown) => {
        setSaving(false);
        toast.error(WORDS.noteFailed, { description: problemDetail(error) });
      },
    );
  };
  return (
    <Button type="button" size="sm" variant="secondary" loading={isSaving} onClick={save}>
      {WORDS.saveNote}
    </Button>
  );
}

function SetReminder({ text, onClose }: { text: string; onClose: () => void }): ReactElement {
  const times = useTimes();
  const [isOpen, setOpen] = useState(false);
  const done = (job: PersonalJob): void => {
    setOpen(false);
    toast.success(job.nextAt === null ? WORDS.doneSoon : fill(WORDS.done, { when: times.moment(job.nextAt) }));
  };
  return (
    <>
      <Button type="button" size="sm" variant="secondary" onClick={() => setOpen(true)}>
        {WORDS.action}
      </Button>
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
            start={{
              ...emptyRoutineDraft('reminder', wallOf(times.zone).shown(times.now)),
              title: firstWords(text, DRAFT_LIMITS.title),
            }}
            onDone={done}
            onCancel={() => setOpen(false)}
          />
        </DialogContent>
      </Dialog>
    </>
  );
}
