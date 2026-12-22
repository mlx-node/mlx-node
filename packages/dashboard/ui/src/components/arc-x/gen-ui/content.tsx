import type { UiNode } from '@mlx-node/genui/types';
import { useEffect, useState, type ReactElement, type ReactNode } from 'react';

import { CodeSteps, type CodeStep } from '../code-steps/code-steps';
import { DetailsRow } from '../details-row/details-row';
import { starCount, wholeStars } from '../star-rating/score';
import { StarRating, StarScore } from '../star-rating/star-rating';
import { TimeLine, type TimeLineEvent } from '../time-line/time-line';
import { isWay } from '../way-icon/ways';
import styles from './gen-ui.module.css';
import { useBinding } from './inputs';
import { flag, kidsOf, numberProp, shown, stringProp, toneOf, useChoice, useUiScope } from './scope';

/** `parts`: the parts inside an event. */
export function UiTimeline({
  node,
  parts,
}: {
  node: UiNode;
  parts: (ids: readonly string[] | undefined) => ReactNode;
}): ReactElement | null {
  const scope = useUiScope();
  const events: TimeLineEvent[] = kidsOf(scope.fence.nodes, node, 'Event').map((event) => {
    const time = shown(event.props.time);
    const { by } = event.props;
    return {
      id: event.id,
      title: shown(event.props.title),
      time: time === '' ? undefined : time,
      by: isWay(by) ? by : undefined,
      tone: toneOf(event.props.tone),
      detail:
        event.text === undefined || event.text === '' ? undefined : (
          <div className={styles.detail}>{scope.markdown(event.text)}</div>
        ),
      parts:
        kidsOf(scope.fence.nodes, event).length === 0 ? undefined : (
          <div className={styles.stack} data-direction="column" data-gap="s" data-align="start">
            {parts(event.kids)}
          </div>
        ),
      delay: scope.delays.get(event.id),
    };
  });
  return events.length === 0 ? null : <TimeLine events={events} />;
}

/** `children`: the steps that could not be read. */
export function UiCodeSteps({ node, children }: { node: UiNode; children: ReactNode }): ReactElement {
  const { fence, steps: choices, watched, covered } = useUiScope();
  const picked = useChoice(choices, node.id);
  const steps: CodeStep[] = kidsOf(fence.nodes, node, 'CodeStep').map((step) => ({
    id: step.id,
    code: typeof step.props.code === 'string' ? step.props.code : '',
    title: stringProp(step, 'title'),
    note: stringProp(step, 'note'),
    file: stringProp(step, 'file'),
    partial: flag(step, 'partial'),
  }));
  return (
    <div className={styles.withBroken}>
      {steps.length > 0 ? (
        <CodeSteps
          steps={steps}
          language={stringProp(node, 'language')}
          file={stringProp(node, 'file')}
          follows={watched}
          picked={picked}
          onPick={(id) => choices.set(node.id, id)}
          covered={covered}
        />
      ) : null}
      {children}
    </div>
  );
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
  const { id } = node;
  const [first] = useState(() => flag(node, 'open'));
  // The page and the chat start with the same look, also when `open` changed in between.
  useEffect(() => {
    if (opened.get(id) === undefined) opened.set(id, first);
  }, [opened, id, first]);
  return (
    <DetailsRow
      label={shown(node.props.label)}
      open={useChoice(opened, id) ?? first}
      onOpenChange={(open) => opened.set(id, open)}
    >
      <div className={styles.column}>{children}</div>
    </DetailsRow>
  );
}
