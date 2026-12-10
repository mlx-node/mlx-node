import { Play } from 'lucide-react';
import type { ReactElement } from 'react';

import { ENGINE } from '../lib/engine-strings';
import type { RemoteState } from '../lib/remote';
import { startHostEngine, useHostEngineAction, useHostEngineOff } from '../lib/remote-engine';
import { Button } from './arc/button/button';

/** Start engine for the host the Remote Engine uses; null while nothing here can start it. */
export function StartHostEngineButton({
  remote,
  variant = 'primary',
}: {
  remote: RemoteState;
  variant?: 'primary' | 'secondary';
}): ReactElement | null {
  const action = useHostEngineAction(remote);
  const off = useHostEngineOff(remote);
  if (off === null || off.reason === 'host-uses-remote-engine') return null;
  // With no local proxy nothing here sees that engine get ready, so a person must be able to connect again.
  const followed = action === 'start' || typeof remote.active.localProxyUrl === 'string';
  if (off.reason === 'engine-starting' && followed) {
    return (
      <Button type="button" variant={variant} size="sm" loading disabled>
        {ENGINE.control.starting}
      </Button>
    );
  }
  return (
    <Button type="button" variant={variant} size="sm" onClick={() => void startHostEngine(remote)}>
      <Play size={16} aria-hidden="true" />
      {off.reason === 'engine-starting' ? ENGINE.host.startAction['engine-starting'] : ENGINE.control.start}
    </Button>
  );
}
