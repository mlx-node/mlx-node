import type { UiNode } from '@mlx-node/genui/types';
import type { ReactElement, ReactNode } from 'react';

import { DetailsRow } from '../details-row/details-row';
import { starCount, wholeStars } from '../star-rating/score';
import { StarRating, StarScore } from '../star-rating/star-rating';
import { TimeLine, type TimeLineEvent } from '../time-line/time-line';
import styles from './gen-ui.module.css';
import { useBinding } from './inputs';
import { flag, kidsOf, numberProp, shown, stringProp, toneOf, useUiScope } from './scope';

export function UiTimeline({ node }: { node: UiNode }): ReactElement | null {
  const scope = useUiScope();
  const events: TimeLineEvent[] = kidsOf(scope.fence.nodes, node, 'Event').map((event) => {
    const time = shown(event.props.time);
    return {
      id: event.id,
      title: shown(event.props.title),
      time: time === '' ? undefined : time,
      tone: toneOf(event.props.tone),
      detail:
        event.text === undefined || event.text === '' ? undefined : (
          <div className={styles.detail}>{scope.markdown(event.text)}</div>
        ),
      delay: scope.delays.get(event.id),
    };
  });
  return events.length === 0 ? null : <TimeLine events={events} />;
}

export function UiRating({ node }: { node: UiNode }): ReactElement {
  const bound = useBinding(node);
  const max = starCount(node.props.max);
  if (bound.name !== undefined) {
    return (
      <StarRating
        label={bound.label}
        value={typeof bound.value === 'number' ? wholeStars(bound.value, max) : 0}
        max={max}
        disabled={!bound.live}
        onValueChange={(score) => bound.set(score)}
      />
    );
  }
  const value = numberProp(node, 'value');
  return <StarScore label={stringProp(node, 'label')} value={value ?? null} text={shown(value)} max={max} />;
}

export function UiDetails({ node, children }: { node: UiNode; children: ReactNode }): ReactElement {
  const { opened } = useUiScope();
  return (
    <DetailsRow
      label={shown(node.props.label)}
      defaultOpen={opened.get(node.id) ?? flag(node, 'open')}
      onOpenChange={(open) => opened.set(node.id, open)}
    >
      <div className={styles.column}>{children}</div>
    </DetailsRow>
  );
}
