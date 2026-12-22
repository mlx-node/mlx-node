import { Power } from 'lucide-react';
import { type ReactElement, useRef, useState } from 'react';

import { Button } from '../../components/arc/button/button';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemDetail } from '../../lib/personal/problem-words';
import { setPower } from '../../lib/personal/writes';
import { useRemoteSnapshot } from '../../lib/remote';
import { toast } from '../../lib/toast';
import { DeleteEverything } from './memory/delete-everything';
import { useExport } from './memory/use-export';
import styles from './off.module.css';

const words = PERSONAL.off;

/** Personal was set up and is off. Its data can leave this computer or go away without turning it on. */
export function Off(): ReactElement {
  const isRemote = useRemoteSnapshot()?.isRemoteSession === true;
  const [isTurningOn, setTurningOn] = useState(false);
  const [asks, setAsks] = useState(false);
  const remove = useRef<HTMLButtonElement>(null);
  const { isRunning, run } = useExport();
  const turnOn = async (): Promise<void> => {
    setTurningOn(true);
    try {
      await setPower(true);
    } catch (error) {
      toast.error(words.onFailed, { description: problemDetail(error) });
    }
    setTurningOn(false);
  };
  return (
    <>
      <EmptyState
        icon={<Power size={20} strokeWidth={1.75} />}
        title={words.title}
        description={words.description}
        action={
          <span className={styles.actions}>
            <Button size="sm" loading={isTurningOn} onClick={() => void turnOn()}>
              {isTurningOn ? words.turningOn : words.on}
            </Button>
            <Button size="sm" variant="secondary" loading={isRunning} onClick={() => void run()}>
              {words.export}
            </Button>
            {isRemote ? null : (
              <Button ref={remove} size="sm" variant="ghost" onClick={() => setAsks(true)}>
                {words.remove}
              </Button>
            )}
          </span>
        }
      />
      <DeleteEverything what="all" open={asks} onOpenChange={setAsks} returnFocus={() => remove.current} />
    </>
  );
}
