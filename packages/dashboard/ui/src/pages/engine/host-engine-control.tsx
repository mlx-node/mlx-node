import { Square } from 'lucide-react';
import { useState, type ReactElement } from 'react';

import { ConfirmDialog } from '../../components/arc-x/confirm-dialog/confirm-dialog';
import { Button } from '../../components/arc/button/button';
import { StartHostEngineButton } from '../../components/host-engine-button';
import { fill } from '../../lib/chat-strings';
import { ENGINE } from '../../lib/engine-strings';
import { errMessage } from '../../lib/errors';
import { formatNumber } from '../../lib/format';
import { activeHostName, type RemoteState } from '../../lib/remote';
import { stopHostEngine, useHostEngineAction, useHostEngineOff } from '../../lib/remote-engine';
import { toast } from '../../lib/toast';
import type { RuntimeLive } from '../../lib/types';
import { engineReports, runningAnswers } from './engine-control';

/** The Engine page's Start / Stop for the paired host whose engine this device uses. */
export function HostEngineControl({
  remote,
  live,
}: {
  remote: RemoteState;
  live: RuntimeLive | undefined;
}): ReactElement | null {
  const host = activeHostName(remote);
  const action = useHostEngineAction(remote);
  const off = useHostEngineOff(remote);
  /** The answer count when the confirm opened, or that it was not known; null while it is closed. */
  const [confirming, setConfirming] = useState<number | 'unknown' | null>(null);

  let button: ReactElement | null = null;
  if (off !== null) {
    button = <StartHostEngineButton remote={remote} />;
  } else if (action === 'stop') {
    button = (
      <Button type="button" variant="secondary" size="sm" loading disabled>
        {ENGINE.control.stopping}
      </Button>
    );
  } else if (remote.active.status === 'connected') {
    const answers = engineReports(live) ? runningAnswers(live) : 'unknown';
    button = (
      <Button
        type="button"
        variant="secondary"
        size="sm"
        onClick={() => {
          if (answers !== 0) {
            setConfirming(answers);
            return;
          }
          stopHostEngine(remote).catch((err: unknown) => {
            toast.error(fill(ENGINE.host.stopFailed, { host }), { description: errMessage(err) });
          });
        }}
      >
        <Square size={16} aria-hidden="true" />
        {ENGINE.control.stop}
      </Button>
    );
  }

  return (
    <>
      {button}
      <ConfirmDialog
        open={confirming !== null}
        onOpenChange={(open) => {
          if (!open) setConfirming(null);
        }}
        focusCancel
        title={fill(ENGINE.host.confirmTitle, { host })}
        description={
          confirming === 'unknown'
            ? ENGINE.host.confirmBodyUnknown
            : confirming === 1
              ? ENGINE.host.confirmBodyOne
              : fill(ENGINE.host.confirmBody, { n: formatNumber(confirming ?? 0) })
        }
        cancelLabel={ENGINE.control.cancel}
        confirmLabel={ENGINE.control.stop}
        workingLabel={ENGINE.control.stopping}
        successLabel={ENGINE.control.stopping}
        tone="danger"
        onConfirm={() => stopHostEngine(remote)}
      />
    </>
  );
}
