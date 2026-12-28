import { useState, type ReactElement } from 'react';

import { Switch } from '../../components/arc/switch/switch';
import { mutate } from '../../lib/api';
import { ENGINE } from '../../lib/engine-strings';
import { errMessage } from '../../lib/errors';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';

const PATH = '/engine/standby';

/** Whether this engine keeps its model in memory. Null: not read yet, or a paired computer with an older Portato. */
export function useStandby(): { on: boolean | null; set: (on: boolean) => void } {
  const { data, patch } = useJson<{ on: boolean }>(PATH);
  const [asked, setAsked] = useState<boolean | null>(null);
  const set = (on: boolean): void => {
    if (asked !== null) return;
    setAsked(on);
    mutate<{ on: boolean }>('PUT', PATH, { on })
      .then(
        (saved) => patch(() => saved),
        (error: unknown) => toast.error(ENGINE.standby.failed, { description: errMessage(error) }),
      )
      .finally(() => setAsked(null));
  };
  return { on: data === undefined ? null : (asked ?? data.on), set };
}

export function StandbySwitch({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }): ReactElement {
  return <Switch label={ENGINE.standby.label} checked={on} onCheckedChange={onChange} />;
}
