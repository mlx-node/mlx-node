import type { ReactElement } from 'react';

import { ConfirmDialog } from '../../components/arc-x/confirm-dialog/confirm-dialog';
import { fill } from '../../lib/chat-strings';
import { formatNumber } from '../../lib/format';
import { useJobs, useSettings } from '../../lib/personal/lists';
import { SETTINGS_PERSONAL } from '../../lib/personal/personal-settings-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { usePersonalValue } from '../../lib/personal/state';
import type { PersonalJob } from '../../lib/personal/types';
import { setPower } from '../../lib/personal/writes';
import { activeHostName, useRemoteSnapshot } from '../../lib/remote';

const words = SETTINGS_PERSONAL.turnOff;
const KINDS = ['reminder', 'routine', 'monitor', 'task'] as const;

function listed(things: readonly string[]): string {
  return things.length < 2
    ? things.join('')
    : `${things.slice(0, -1).join(', ')}${words.and}${things[things.length - 1]!}`;
}

/** "3 reminders, 5 routines and the brief stop." Null `jobs`: the list is not there. */
export function whatStops(jobs: readonly PersonalJob[] | null, hasBrief: boolean): string {
  if (jobs === null) return words.unknown;
  const counts = KINDS.map((kind) => ({
    kind,
    n: jobs.filter((job) => job.kind === kind && job.state === 'on').length,
  })).filter(({ n }) => n > 0);
  const things = counts.map(({ kind, n }) =>
    n === 1 ? words.kinds[kind][0] : fill(words.kinds[kind][1], { n: formatNumber(n) }),
  );
  if (hasBrief) things.push(words.brief);
  if (things.length === 0) return words.nothing;
  const isOne = things.length === 1 && (counts.length === 0 || counts[0]!.n === 1);
  const text = fill(isOne ? words.stopsOne : words.stops, { things: listed(things) });
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export interface TurnOffProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  returnFocus?: () => HTMLElement | null;
}

/** The question before Personal goes off: what stops, and that the notes stay. */
export function TurnOff({ open, onOpenChange, returnFocus }: TurnOffProps): ReactElement {
  const jobs = useJobs();
  const settings = useSettings();
  const hasProblem = usePersonalValue((state) => state !== null && state.problem !== null);
  const isRunning = usePersonalValue(
    (state) => state !== null && (state.now.running !== null || state.now.turn !== null),
  );
  const remote = useRemoteSnapshot();
  const kept = remote?.isRemoteSession === true ? fill(words.keptThere, { host: activeHostName(remote) }) : words.kept;
  const stops = hasProblem ? words.laterToo : whatStops(jobs.data, settings.data?.brief.on === true);
  return (
    <ConfirmDialog
      open={open}
      onOpenChange={onOpenChange}
      focusCancel
      tone="neutral"
      title={words.title}
      description={[stops, ...(isRunning ? [words.running] : []), kept].join(' ')}
      confirmLabel={words.confirm}
      workingLabel={words.working}
      successLabel={words.done}
      errorTitle={words.failed}
      onConfirm={async () => {
        try {
          await setPower(false);
        } catch (error) {
          throw new Error(problemWords(error), { cause: error });
        }
      }}
      returnFocus={returnFocus}
    />
  );
}
