import type { ReactElement } from 'react';

import { Button } from '../../components/arc/button/button';
import { useHost } from '../../lib/host';
import { UPDATE } from '../../lib/update-strings';
import { answersRunning, postUpdateAction, RestartAction, useUpdateRow } from '../../shell/update-notice';
import { chatActivity, useChatHost } from '../chat/use-chat-host';
import { Row } from './fonts-section';
import styles from './settings.module.css';

/** The app's own update under the Settings header: its state and the action that fits. Hidden where there is none. */
export function UpdatesRow(): ReactElement | null {
  const row = useUpdateRow(useHost().data?.platform);
  const answers = answersRunning(chatActivity(useChatHost()));
  if (row === null) return null;
  let action: ReactElement | null = null;
  if (row.action === 'restart') {
    action = (
      <RestartAction
        answers={answers}
        installing={row.busy}
        size="sm"
        variant="secondary"
        label={UPDATE.settings.restart}
      />
    );
  } else if (row.action === 'download') {
    action = (
      <Button variant="secondary" size="sm" onClick={() => void postUpdateAction('download')}>
        {UPDATE.settings.download}
      </Button>
    );
  } else if (row.action === 'check') {
    action = (
      <Button variant="secondary" size="sm" disabled={row.busy} onClick={() => void postUpdateAction('check')}>
        {UPDATE.settings.check}
      </Button>
    );
  }
  return (
    <div className={styles.updates}>
      <div className={styles.group}>
        <Row kind="control" label={UPDATE.settings.label}>
          <div className={styles.controlLine}>
            <p className={styles.controlNote} role="status" aria-live="polite">
              {row.text}
            </p>
            {action}
          </div>
        </Row>
      </div>
    </div>
  );
}
