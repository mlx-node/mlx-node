import { CircleAlert, LockKeyhole, RefreshCw } from 'lucide-react';
import type { ReactElement } from 'react';

import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { fill } from '../../lib/chat-strings';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords } from '../../lib/personal/problem-words';
import type { PersonalState } from '../../lib/personal/types';
import { resetPersonal } from '../../lib/personal/writes';
import { activeHostName, useRemoteSnapshot } from '../../lib/remote';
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

/** The data of Personal does not open: what is wrong, and the way out of it. No paired device may set the file aside. */
export function StoreProblem({ problem }: { problem: NonNullable<PersonalState['problem']> }): ReactElement {
  const remote = useRemoteSnapshot();
  const host = remote?.isRemoteSession === true ? activeHostName(remote) : null;
  const words = PERSONAL.store[problem];
  const { aside, confirm, confirmText, working, done } = PERSONAL.store.unreadable;
  return (
    <EmptyState
      icon={ICONS[problem]}
      title={words.title}
      description={host === null ? words.description : fill(words.there, { host })}
      action={
        problem === 'unreadable' && host === null ? (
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
        ) : problem === 'locked' || problem === 'unreadable' ? (
          <LookAgain />
        ) : undefined
      }
    />
  );
}
