// Adapted from the Arc item date-picker (MIT) and the Arc Pro component date-reel (not MIT); see
// components/arc/PROVENANCE.md.
import { Clock } from 'lucide-react';
import { useMemo, useRef, useState, type ReactElement, type Ref } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { PickerField } from '../picker-field/picker-field';
import { Reels, type ReelColumn, type ReelsHandle } from '../reels/reels';
import { HOURS, stepDown, timeOfClock, timeText, twoDigits, type TimeStep } from './day-time';
import styles from './time-field.module.css';

export interface TimeFieldProps {
  label: string;
  /** Minutes from 00:00; null: not set. */
  value: number | null;
  /** Minutes between two rows. */
  step: TimeStep;
  disabled?: boolean;
  onValueChange: (minutes: number | null) => void;
}

/** A time of day in a field; a press opens two reels. Opening it never sets a time. */
export function TimeField({ label, value, step, disabled = false, onValueChange }: TimeFieldProps): ReactElement {
  const [open, setOpen] = useState(false);
  const reels = useRef<ReelsHandle>(null);

  const set = (entries: readonly number[]): void => {
    const minutes = (entries[0] ?? 0) * 60 + (entries[1] ?? 0) * step;
    if (minutes !== value) onValueChange(minutes);
  };
  /** A reel that a person still turns counts as it lands; with `always`, also the time nobody turned. */
  const close = (always: boolean): void => {
    const stand = reels.current?.land();
    if (stand !== undefined && (always || stand.turned)) set(stand.entries);
    setOpen(false);
  };

  return (
    <PickerField
      label={label}
      icon={<Clock size={16} strokeWidth={1.75} />}
      text={value === null ? null : timeText(value)}
      placeholder={CHAT.genui.pickTime}
      disabled={disabled}
      open={open}
      onOpenChange={(next) => (next ? setOpen(true) : close(false))}
      focusFirst={(panel) => panel.querySelector<HTMLElement>('[role="spinbutton"]')}
      onClear={() => {
        reels.current?.land();
        onValueChange(null);
        setOpen(false);
      }}
      onDone={() => close(true)}
      panelClassName={styles.panel}
    >
      <TimeReels key={step} ref={reels} value={value} step={step} onRest={set} onEnter={() => close(true)} />
    </PickerField>
  );
}

interface TimeReelsProps {
  value: number | null;
  step: TimeStep;
  onRest: (entries: number[]) => void;
  onEnter: () => void;
  ref: Ref<ReelsHandle>;
}

function TimeReels({ value, step, onRest, onEnter, ref }: TimeReelsProps): ReactElement {
  /** The last time there was; with none, the time of now as the reels came. */
  const [shown, setShown] = useState(() => value ?? timeOfClock(new Date(), step));
  if (value !== null && value !== shown) setShown(value);
  const columns = useMemo<readonly ReelColumn[]>(
    () => [
      { label: CHAT.genui.hour, count: HOURS, loop: true, align: 'end', page: 6, text: twoDigits },
      {
        label: CHAT.genui.minute,
        count: 60 / step,
        loop: true,
        align: 'start',
        page: Math.max(1, Math.round(15 / step)),
        text: (entry) => twoDigits(entry * step),
      },
    ],
    [step],
  );
  const time = stepDown(shown, step);
  return (
    <Reels
      ref={ref}
      columns={columns}
      value={[Math.floor(time / 60), (time % 60) / step]}
      onRest={onRest}
      onEnter={onEnter}
    />
  );
}
