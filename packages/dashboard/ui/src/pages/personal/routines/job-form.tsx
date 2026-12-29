import { type ReactElement, useEffect, useRef, useState } from 'react';

import {
  AT_ONCE,
  type DraftField,
  NextTimes,
  type RoutineDraft,
  RoutineForm,
  type RoutineFormProps,
  tidyDraft,
} from '../../../components/arc-x/agent-routines/routine-form';
import { LiveLabel } from '../../../components/arc-x/live-label/live-label';
import { useSettings } from '../../../lib/personal/lists';
import { problemWords } from '../../../lib/personal/problem-words';
import { usePersonalValue } from '../../../lib/personal/state';
import { useTimes } from '../../../lib/personal/times';
import { JOB_KINDS, type JobInput, type PersonalJob } from '../../../lib/personal/types';
import { movedPlan, shownJob, type Wall, wallOf } from '../../../lib/personal/wall-time';
import { addJob, changeJobInput, setJobState } from '../../../lib/personal/writes';
import { pickFolder } from '../../../lib/pick-folder';
import { dropForm, keepForm, keptForm } from './kept-forms';
import { ROUTINES_PAGE } from './routines-strings';
import { usePreview } from './use-preview';

const WORDS = ROUTINES_PAGE.form;

const FIELDS = [
  'title',
  'task',
  'tellWhen',
  'stopWhen',
  'reads',
  'delivery',
  'plan',
  'target',
  'atNight',
] as const satisfies ReadonlyArray<keyof JobInput>;

/** What the form has in another way than the job. The rest is not sent. */
export function changeOf(job: JobInput, input: JobInput): Partial<JobInput> {
  const changed = FIELDS.filter((field) => JSON.stringify(input[field]) !== JSON.stringify(job[field]));
  return Object.fromEntries(changed.map((field) => [field, input[field]])) as Partial<JobInput>;
}

/** Where the form of a job starts, on this window's clock. The one time of a job that ended has passed. */
function draftOf(job: PersonalJob, wall: Wall, now: number): RoutineDraft {
  const draft = shownJob(job, wall);
  if (job.state !== 'ended' || job.plan.type !== 'once') return draft;
  const HOUR = 3_600_000;
  const at = job.kind === 'task' ? AT_ONCE : Math.ceil((now + HOUR) / HOUR) * HOUR;
  return { ...draft, plan: { type: 'once', at } };
}

export interface JobFormProps {
  /** The job to change; null for a new one. */
  job: PersonalJob | null;
  /** Where a new one starts, on this window's clock. */
  start?: RoutineDraft;
  /** `start` is what was typed before. */
  isTyped?: boolean;
  /** The page keeps what was typed. */
  onDraft?: (draft: RoutineDraft) => void;
  /** The gap in the task of its template. */
  gap?: RoutineFormProps['gap'];
  focus?: DraftField;
  /** It is saved, also when the form went away meanwhile: a job that is on again moves to another list. Not after `onCancel`. */
  onDone: (job: PersonalJob) => void;
  onCancel: () => void;
}

type Shown = { draft: RoutineDraft; problem: string };

/**
 * The sentence form of a new job or of one that is changed, with its next times. It saves by itself and stays open with
 * the reason when the host refuses.
 */
export function JobForm({
  job: given,
  start,
  isTyped,
  gap,
  focus,
  onDraft,
  onDone,
  onCancel,
}: JobFormProps): ReactElement {
  // As it was when the form opened: what the chat changes meanwhile is no change of this form.
  const [job] = useState(given);
  const times = useTimes();
  const isBriefOff = useSettings().data?.brief.on === false;
  const sources = usePersonalValue((state) => state?.sources);
  const wall = wallOf(times.zone);
  const now = wall.shown(times.now);
  const [typed] = useState(() => (job === null ? null : (keptForm(job) ?? null)));
  const [first] = useState<RoutineDraft>(() => typed ?? (job === null ? start! : draftOf(job, wall, now)));
  useEffect(() => {
    // Open from now on, also when nothing is typed yet.
    if (job !== null && keptForm(job) === undefined) keepForm(job, null);
  }, [job]);
  const [draft, setDraft] = useState(first);
  const [refused, setRefused] = useState<Shown | null>(null);
  const [isBusy, setBusy] = useState(false);
  const isLeft = useRef(false);
  const done = useRef(onDone);
  done.current = onDone;

  const inputOf = (value: RoutineDraft): JobInput => {
    const tidy = tidyDraft(value);
    return { ...tidy, plan: movedPlan(tidy.plan, wall.real) };
  };
  const preview = usePreview(inputOf(draft), times.now, job?.id);

  const save = async (input: JobInput): Promise<PersonalJob> => {
    if (job === null) return addJob(input);
    const change = changeOf(job, input);
    const saved = Object.keys(change).length === 0 ? job : await changeJobInput(job.id, change);
    return job.state === 'ended' ? setJobState(job.id, 'on') : saved;
  };

  const submit = async (value: RoutineDraft): Promise<void> => {
    setRefused(null);
    setBusy(true);
    try {
      const saved = await save(inputOf(value));
      if (job !== null) dropForm(job.id);
      if (!isLeft.current) done.current(saved);
    } catch (error) {
      setRefused({ draft, problem: problemWords(error) });
    } finally {
      setBusy(false);
    }
  };

  const submitLabel =
    job === null || (job.state === 'ended' && job.plan.type === 'once')
      ? undefined
      : job.state === 'ended'
        ? WORDS.saveOn
        : WORDS.save;

  return (
    <RoutineForm
      value={draft}
      onChange={(next) => {
        setDraft(next);
        if (job !== null) keepForm(job, next);
        onDraft?.(next);
      }}
      now={now}
      kinds={job === null ? JOB_KINDS : undefined}
      autoFocus={focus ?? true}
      isTyped={isTyped === true || typed !== null}
      gap={gap}
      sources={sources}
      // A refusal is about what was sent: the next change takes it away.
      problem={refused?.draft === draft ? refused.problem : preview.problem}
      preview={
        preview.isLooking && draft.target !== null ? (
          <LiveLabel active className="text-secondary">
            {WORDS.looking[draft.target.type]}
          </LiveLabel>
        ) : preview.isFailed ? (
          <p className="text-secondary">{WORDS.noTimes}</p>
        ) : (
          <NextTimes
            times={preview.next.map(wall.shown)}
            now={now}
            looksAtOnce={job === null && draft.kind === 'monitor'}
            isOld={preview.isOld}
          />
        )
      }
      onPickFolder={() => pickFolder('watch')}
      submitLabel={submitLabel}
      busy={isBusy}
      isBriefOff={isBriefOff}
      onSubmit={(value) => void submit(value)}
      onCancel={() => {
        isLeft.current = true;
        if (job !== null) dropForm(job.id);
        onCancel();
      }}
    />
  );
}
