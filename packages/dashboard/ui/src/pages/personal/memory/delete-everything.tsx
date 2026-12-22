import type { ReactElement } from 'react';

import { ConfirmDialog } from '../../../components/arc-x/confirm-dialog/confirm-dialog';
import { fill } from '../../../lib/chat-strings';
import { formatNumber } from '../../../lib/format';
import { problemWords } from '../../../lib/personal/problem-words';
import { usePersonalValue } from '../../../lib/personal/state';
import { resetPersonal } from '../../../lib/personal/writes';
import { toast } from '../../../lib/toast';
import { MEMORY_PAGE } from './memory-strings';

const words = MEMORY_PAGE.removeAll;

export interface DeleteEverythingProps {
  /** `memory`: the notes. `all`: Personal as it was before the first run. */
  what: 'memory' | 'all';
  /** Of the notes, for the question; null when it is not known. */
  notes?: number | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onDone?: () => void;
  returnFocus?: () => HTMLElement | null;
}

/** The one question before everything goes. The host refuses it for a paired device, so no page there offers it. */
export function DeleteEverything({
  what,
  notes = null,
  open,
  onOpenChange,
  onDone,
  returnFocus,
}: DeleteEverythingProps): ReactElement {
  const agent = usePersonalValue((state) => state?.agentName ?? '');
  const goes =
    notes === null
      ? words.memory.unknown
      : notes === 0
        ? words.memory.none
        : notes === 1
          ? words.memory.one
          : words.memory.many;
  return (
    <ConfirmDialog
      open={open}
      onOpenChange={onOpenChange}
      focusCancel
      title={words[what].title}
      description={
        what === 'all'
          ? fill(words.all.text, { agent })
          : `${fill(goes, { agent, n: formatNumber(notes ?? 0) })} ${words.memory.stays}`
      }
      confirmLabel={words[what].confirm}
      workingLabel={words.working}
      successLabel={words[what].done}
      errorTitle={words.failed}
      onConfirm={async () => {
        try {
          await resetPersonal(what);
        } catch (error) {
          throw new Error(problemWords(error), { cause: error });
        }
        toast.success(words[what].done);
      }}
      onDone={onDone}
      returnFocus={returnFocus}
    />
  );
}
