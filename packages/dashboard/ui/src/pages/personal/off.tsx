import { Power } from 'lucide-react';
import { type ReactElement, useState } from 'react';

import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { Button } from '../../components/arc/button/button';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { getExport } from '../../lib/personal/api';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { saveText } from '../../lib/personal/save-text';
import { resetPersonal, setPower } from '../../lib/personal/writes';
import { toast } from '../../lib/toast';
import styles from './off.module.css';

const words = PERSONAL.off;

async function deleteEverything(): Promise<void> {
  try {
    await resetPersonal('all');
  } catch (error) {
    throw new Error(problemWords(error), { cause: error });
  }
}

/** Personal was set up and is off. Its data can leave this computer or go away without turning it on. */
export function Off(): ReactElement {
  const [busy, setBusy] = useState<'on' | 'export' | null>(null);
  const run = async (what: 'on' | 'export', call: () => Promise<unknown>, failed: string): Promise<void> => {
    setBusy(what);
    try {
      await call();
    } catch (error) {
      toast.error(failed, { description: problemWords(error) });
    }
    setBusy(null);
  };
  const exportAll = async (): Promise<void> => {
    const { name, text } = await getExport();
    saveText(name, text);
  };
  return (
    <EmptyState
      icon={<Power size={20} strokeWidth={1.75} />}
      title={words.title}
      description={words.description}
      action={
        <span className={styles.actions}>
          <Button
            size="sm"
            loading={busy === 'on'}
            onClick={() => void run('on', () => setPower(true), PERSONAL.firstRun.failed)}
          >
            {busy === 'on' ? words.turningOn : words.on}
          </Button>
          <Button
            size="sm"
            variant="secondary"
            loading={busy === 'export'}
            onClick={() => void run('export', exportAll, words.exportFailed)}
          >
            {words.export}
          </Button>
          <ConfirmPopover
            trigger={{ kind: 'button', label: words.remove, size: 'sm', variant: 'ghost' }}
            title={words.confirm}
            description={words.confirmText}
            confirmLabel={words.confirmLabel}
            workingLabel={words.working}
            successLabel={words.done}
            onConfirm={deleteEverything}
          />
        </span>
      }
    />
  );
}
