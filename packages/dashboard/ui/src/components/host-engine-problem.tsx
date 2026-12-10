import type { ReactElement } from 'react';

import { fill } from '../lib/chat-strings';
import { ENGINE } from '../lib/engine-strings';
import type { ConnectProblem } from '../lib/remote-engine';
import { LiveLabel } from './arc-x/live-label/live-label';
import { Alert } from './arc/alert/alert';
import styles from './host-engine-problem.module.css';

/** Why a connect to `host` was refused; while its engine starts, the line of that start in the same place. */
export function HostEngineProblem({
  problem,
  host,
  starting,
}: {
  problem: ConnectProblem;
  host: string;
  starting: boolean;
}): ReactElement {
  return (
    <div className={styles.problem} data-starting={starting ? '' : undefined}>
      <Alert tone={problem.tone} title={problem.title}>
        {problem.body}
      </Alert>
      {starting ? (
        <p className={styles.starting} role="status">
          <LiveLabel active>{fill(ENGINE.host.connecting, { host })}</LiveLabel>
        </p>
      ) : null}
    </div>
  );
}
