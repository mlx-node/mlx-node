import { CalendarClock, Clock, Ellipsis, Pause, Play, Settings } from 'lucide-react';
import { type ReactElement, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { IconButton } from '../../../components/arc-x/icon-button/icon-button';
import { Menu, MenuItem, MenuSeparator } from '../../../components/arc-x/menu/menu';
import { THREAD } from '../../../components/personal/thread-strings';
import { PERSONAL } from '../../../lib/personal/personal-strings';
import { problemWords } from '../../../lib/personal/problem-words';
import { usePersonalValue } from '../../../lib/personal/state';
import { pausePersonal, resumePersonal } from '../../../lib/personal/writes';
import { toast } from '../../../lib/toast';
import { PERSONAL_SETTINGS } from '../addresses';

const WORDS = THREAD.menu;
const ICON = { size: 14, strokeWidth: 1.75 } as const;

/** Pause, or Resume, and the settings. The status line says that Personal is paused, and until when. */
export function PauseMenu(): ReactElement {
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const isPaused = usePersonalValue((state) => state?.isPaused === true);
  const run = (call: Promise<unknown>): void =>
    void call.catch((error: unknown) => void toast.error(problemWords(error)));
  return (
    <Menu
      label={WORDS.label}
      open={open}
      onOpenChange={setOpen}
      side="bottom"
      align="end"
      trigger={<IconButton label={WORDS.label} icon={<Ellipsis size={16} strokeWidth={1.75} />} />}
    >
      {isPaused ? (
        <MenuItem icon={<Play {...ICON} />} label={WORDS.resume} onSelect={() => run(resumePersonal())} />
      ) : (
        <>
          <MenuItem icon={<Clock {...ICON} />} label={WORDS.hour} onSelect={() => run(pausePersonal('hour'))} />
          <MenuItem
            icon={<CalendarClock {...ICON} />}
            label={WORDS.tomorrow}
            onSelect={() => run(pausePersonal('tomorrow'))}
          />
          <MenuItem icon={<Pause {...ICON} />} label={WORDS.pause} onSelect={() => run(pausePersonal(null))} />
        </>
      )}
      <MenuSeparator />
      <MenuItem
        icon={<Settings {...ICON} />}
        label={PERSONAL.store.settings}
        onSelect={() => void navigate(PERSONAL_SETTINGS)}
      />
    </Menu>
  );
}
