import { useEffect, useRef } from 'react';

import type { RoutineDraft } from '../../../components/arc-x/agent-routines/routine-form';
import { onForget } from '../../../lib/personal/resource';
import type { PersonalJob } from '../../../lib/personal/types';

/**
 * The forms of jobs that are there already, on a card in the conversation and on Routines: open, and what was typed in
 * them. They outlive a look at another page. `of` is the job they began with.
 */
const forms = new Map<string, { of: string; draft: RoutineDraft | null }>();
/** The job whose form is open on Routines. */
let onRoutines: string | null = null;

onForget(() => {
  forms.clear();
  onRoutines = null;
});

/** What the form changes: a job with another plan by now is no job of an old form. */
const nameOf = ({
  title,
  task,
  tellWhen,
  stopWhen,
  reads,
  delivery,
  plan,
  target,
  atNight,
  state,
  proposal,
}: PersonalJob): string =>
  JSON.stringify([title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight, state, proposal]);

/** What was typed in the open form of this job, null for nothing yet; undefined when no form of it is open. */
export function keptForm(job: PersonalJob): RoutineDraft | null | undefined {
  const form = forms.get(job.id);
  return form?.of === nameOf(job) ? form.draft : undefined;
}

export function keepForm(job: PersonalJob, draft: RoutineDraft | null): void {
  forms.set(job.id, { of: nameOf(job), draft });
}

/** It was saved or cancelled. */
export function dropForm(id: string): void {
  forms.delete(id);
}

/** Opens the form on Routines again that was open when the user left. `jobs`: null until they are loaded. */
export function useFormAgain(
  { openId, isEdited }: { openId: string | null; isEdited: boolean },
  jobs: readonly PersonalJob[] | null,
  open: (id: string) => void,
): void {
  const isLooked = useRef(false);
  useEffect(() => {
    if (jobs === null) return;
    if (!isLooked.current) {
      isLooked.current = true;
      const left = openId === null ? jobs.find(({ id }) => id === onRoutines) : undefined;
      if (left !== undefined && keptForm(left) !== undefined) {
        open(left.id);
        return;
      }
    }
    onRoutines = isEdited ? openId : null;
  });
}
