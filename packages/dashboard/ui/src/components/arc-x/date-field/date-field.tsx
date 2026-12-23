// Adapted from the Arc item date-picker (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import { Calendar } from 'lucide-react';
import { useEffect, useRef, useState, type ReactElement } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { useStaticMotion } from '../motion/use-static-motion';
import { PickerField } from '../picker-field/picker-field';
import { showDay, type Day, type DayLimits } from './calendar-day';
import styles from './date-field.module.css';
import { MonthPanel } from './month-panel';

export interface DateFieldProps extends DayLimits {
  label: string;
  /** null: not set. */
  value: Day | null;
  disabled?: boolean;
  onValueChange: (day: Day | null) => void;
}

/** ms the calendar stays after a pick, so the disk is seen to land on the day. */
const STAY = 180;

/** A date in a field; a press opens its month. Opening it never sets a date. */
export function DateField(props: DateFieldProps): ReactElement {
  const { label, value, min, max, disabled = false, onValueChange } = props;
  const still = useStaticMotion();
  const [open, setOpen] = useState(false);
  const closing = useRef(0);
  useEffect(() => () => window.clearTimeout(closing.current), []);

  const change = (next: boolean): void => {
    window.clearTimeout(closing.current);
    setOpen(next);
  };

  return (
    <PickerField
      label={label}
      icon={<Calendar size={16} strokeWidth={1.75} />}
      text={value === null ? null : showDay(value)}
      placeholder={CHAT.genui.pickDate}
      disabled={disabled}
      open={open}
      onOpenChange={change}
      focusFirst={(panel) => panel.querySelector<HTMLElement>('[data-present] [data-day][tabindex="0"]')}
      onClear={() => {
        onValueChange(null);
        change(false);
      }}
      panelClassName={styles.panel}
    >
      <MonthPanel
        value={value}
        min={min}
        max={max}
        onPick={(day) => {
          // Also the day that shows already: it can stand there only because of a limit that moved.
          onValueChange(day);
          window.clearTimeout(closing.current);
          if (still) setOpen(false);
          else closing.current = window.setTimeout(() => setOpen(false), STAY);
        }}
      />
    </PickerField>
  );
}
