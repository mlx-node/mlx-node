import { CircleAlert, LockKeyhole, RefreshCw } from 'lucide-react';
import type { ReactElement } from 'react';

import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords } from '../../lib/personal/problem-words';
import type { PersonalState } from '../../lib/personal/types';
import { resetPersonal } from '../../lib/personal/writes';
import { LookAgain } from './look-again';

const ICONS = {
  locked: <LockKeyhole size={20} strokeWidth={1.75} />,
  unreadable: <CircleAlert size={20} strokeWidth={1.75} />,
  newer: <RefreshCw size={20} strokeWidth={1.75} />,
};

async function setAside(): Promise<void> {
  try {
    await resetPersonal('aside');
  } catch (error) {
    throw new Error(problemWords(error), { cause: error });
  }
}

/** The data of Personal does not open: what is wrong, and the way out of it. */
export function StoreProblem({ problem }: { problem: NonNullable<PersonalState['problem']> }): ReactElement {
  const words = PERSONAL.store[problem];
  const { aside, confirm, confirmText, working, done } = PERSONAL.store.unreadable;
  return (
    <EmptyState
      icon={ICONS[problem]}
      title={words.title}
      description={words.description}
      action={
        problem === 'unreadable' ? (
          <ConfirmPopover
            trigger={{ kind: 'button', label: aside, size: 'sm', variant: 'secondary' }}
            title={confirm}
            description={confirmText}
            confirmLabel={aside}
            workingLabel={working}
            successLabel={done}
            tone="neutral"
            onConfirm={setAside}
          />
        ) : problem === 'locked' ? (
          <LookAgain />
        ) : undefined
      }
    />
  );
}
