import type { UiNode, UiValue } from '@mlx-node/genui/types';
import type { ReactElement } from 'react';

import { CheckRow } from '../check-row/check-row';
import { dayText, parseDay, type Day } from '../date-field/calendar-day';
import { DateField } from '../date-field/date-field';
import { parseTime, stepOf, timeText } from '../time-field/day-time';
import { TimeField } from '../time-field/time-field';
import { useBinding } from './inputs';

export function UiCheck({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  return (
    <CheckRow
      label={bound.label}
      checked={bound.value === true}
      disabled={!bound.live}
      onCheckedChange={(on) => bound.set(on)}
    />
  );
}

function dayOf(value: UiValue | undefined): Day | null {
  return typeof value === 'string' ? parseDay(value) : null;
}

export function UiDateField({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  return (
    <DateField
      label={bound.label}
      value={dayOf(bound.value)}
      min={dayOf(node.props.min) ?? undefined}
      max={dayOf(node.props.max) ?? undefined}
      disabled={!bound.live}
      onValueChange={(day) => bound.set(day === null ? '' : dayText(day))}
    />
  );
}

export function UiTimeField({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  return (
    <TimeField
      label={bound.label}
      value={typeof bound.value === 'string' ? parseTime(bound.value) : null}
      step={stepOf(node.props.step)}
      disabled={!bound.live}
      onValueChange={(minutes) => bound.set(minutes === null ? '' : timeText(minutes))}
    />
  );
}
