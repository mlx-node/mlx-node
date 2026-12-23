import { Clock, MoonStar, Sunrise } from 'lucide-react';
import { type ReactElement, useState } from 'react';

import { EVENING_TIME, whenAt } from '../../../../src/personal/day-words.js';
import { useSettings } from '../../lib/personal/lists';
import { useTimes } from '../../lib/personal/times';
import type { PersonalMessage, When } from '../../lib/personal/types';
import { Menu, MenuItem } from '../arc-x/menu/menu';
import { Button } from '../arc/button/button';
import { THREAD } from './thread-strings';

type Later = Extract<When, string>;

const CHOICES: ReadonlyArray<{ when: Later; icon: ReactElement }> = [
  { when: 'hour', icon: <Clock size={14} strokeWidth={1.75} /> },
  { when: 'evening', icon: <MoonStar size={14} strokeWidth={1.75} /> },
  { when: 'tomorrow', icon: <Sunrise size={14} strokeWidth={1.75} /> },
];

const DAYTIME_QUIET = { on: false, from: '', to: '' };

/** "Later" and when: each choice with the time it stands for now. */
export function LaterButton({
  message,
  isOff,
  onPick,
}: {
  message: PersonalMessage;
  isOff: boolean;
  onPick: (when: Later) => void;
}): ReactElement {
  const [open, setOpen] = useState(false);
  const times = useTimes();
  const quiet = useSettings().data?.quiet ?? DAYTIME_QUIET;
  return (
    <Menu
      label={`${THREAD.later.menu}: ${message.title}`}
      open={open}
      onOpenChange={setOpen}
      align="end"
      trigger={
        <Button type="button" size="sm" variant="secondary" disabled={isOff}>
          {THREAD.later.button}
        </Button>
      }
    >
      {CHOICES.map(({ when, icon }) => {
        const at = whenAt(when, { now: times.now, zone: times.zone }, quiet);
        const isLate = when === 'evening' && times.clock(at) !== EVENING_TIME;
        return (
          <MenuItem
            key={when}
            icon={icon}
            label={isLate ? THREAD.later.late : THREAD.later[when]}
            end={times.clock(at)}
            onSelect={() => onPick(when)}
          />
        );
      })}
    </Menu>
  );
}
