import { CircleAlert, LockKeyhole, RefreshCw } from 'lucide-react';
import { type ReactElement, useRef, useState } from 'react';

import { ButtonLink } from '../../components/arc-x/button-link/button-link';
import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { Button } from '../../components/arc/button/button';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { fill } from '../../lib/chat-strings';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { usePersonalValue } from '../../lib/personal/state';
import type { PersonalState } from '../../lib/personal/types';
import { resetPersonal } from '../../lib/personal/writes';
import { activeHostName, useRemoteSnapshot } from '../../lib/remote';
import { PERSONAL_SETTINGS } from './addresses';
import { LookAgain } from './look-again';
import styles from './off.module.css';
import { TurnOff } from './turn-off';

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

/** Off and the settings are not in that data, so they work also now. */
function Meanwhile(): ReactElement | null {
  const isSetUp = usePersonalValue((state) => state?.isSetUp === true);
  const isOn = usePersonalValue((state) => state?.on === true);
  const [asks, setAsks] = useState(false);
  const off = useRef<HTMLButtonElement>(null);
  const settings = useRef<HTMLSpanElement>(null);
  if (!isSetUp) return null;
  return (
    <>
      {isOn ? (
        <Button ref={off} size="sm" variant="ghost" onClick={() => setAsks(true)}>
          {PERSONAL.store.turnOff}
        </Button>
      ) : null}
      <span ref={settings}>
        <ButtonLink to={PERSONAL_SETTINGS} size="sm" variant="ghost">
          {PERSONAL.store.settings}
        </ButtonLink>
      </span>
      <TurnOff
        open={asks}
        onOpenChange={setAsks}
        returnFocus={() => off.current ?? settings.current?.querySelector('a') ?? null}
      />
    </>
  );
}

/** The data of Personal does not open: what is wrong, and the way out of it. No paired device may set the file aside. */
export function StoreProblem({ problem }: { problem: NonNullable<PersonalState['problem']> }): ReactElement {
  const remote = useRemoteSnapshot();
  const host = remote?.isRemoteSession === true ? activeHostName(remote) : null;
  const isOff = usePersonalValue((state) => state?.isSetUp === true && !state.on);
  const words = PERSONAL.store[problem];
  const description = host === null ? words.description : fill(words.there, { host });
  const { aside, confirm, confirmText, working, done } = PERSONAL.store.unreadable;
  return (
    <EmptyState
      icon={ICONS[problem]}
      title={words.title}
      description={isOff ? `${description} ${PERSONAL.store.isOff}` : description}
      action={
        <span className={styles.actions}>
          {problem === 'unreadable' && host === null ? (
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
          ) : null}
          <Meanwhile />
        </span>
      }
    />
  );
}
