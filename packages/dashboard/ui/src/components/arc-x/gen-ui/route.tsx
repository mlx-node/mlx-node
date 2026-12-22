import type { UiNode, UiValue } from '@mlx-node/genui/types';
import { useContext, useMemo, type ReactElement, type ReactNode } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import { InPanel } from '../panel/panel';
import type { Point } from '../route-map/labels';
import { RouteMap } from '../route-map/route-map';
import type { RouteArea, RoutePlace, RouteStop } from '../route-map/types';
import { isWay } from '../way-icon/ways';
import styles from './gen-ui.module.css';
import { openMaps } from './open-maps';
import { CardTitle, kidsOf, numberProp, stringProp, toneOf, useChoice, useUiScope } from './scope';

const listOf = (value: UiValue | undefined): readonly UiValue[] => (Array.isArray(value) ? value : []);

function fieldsOf(value: UiValue): Readonly<Record<string, UiValue | undefined>> {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? value : {};
}

function placeOf(value: UiValue): RoutePlace {
  const { name, x, y } = fieldsOf(value);
  const at = typeof x === 'number' && typeof y === 'number' ? { x, y } : {};
  return { name: typeof name === 'string' ? name : '', ...at };
}

function areaOf(value: UiValue): RouteArea[] {
  const { kind, name, shape } = fieldsOf(value);
  const points = listOf(shape).flatMap((pair): Point[] => {
    const [x, y] = listOf(pair);
    return typeof x === 'number' && typeof y === 'number' ? [{ x, y }] : [];
  });
  if (points.length < 3) return [];
  return [
    { kind: kind === 'park' ? 'park' : 'water', name: typeof name === 'string' ? name : undefined, shape: points },
  ];
}

/** `parts`: the parts inside a stop. */
export function UiRoute({
  node,
  parts,
}: {
  node: UiNode;
  parts: (ids: readonly string[] | undefined) => ReactNode;
}): ReactElement | null {
  const { fence, delays, steps } = useUiScope();
  const picked = useChoice(steps, node.id);
  const inPanel = useContext(InPanel);
  const card = useContext(CardTitle);
  const { places, areas, order } = useMemo(
    () => ({
      places: listOf(node.props.places).map(placeOf),
      areas: listOf(node.props.areas).flatMap(areaOf),
      order: listOf(node.props.stops).map(fieldsOf),
    }),
    [node],
  );
  const stops = order.flatMap(({ id, place }): RouteStop[] => {
    const stop = typeof id === 'string' ? fence.nodes.get(id) : undefined;
    if (stop === undefined || typeof place !== 'number' || places[place] === undefined) return [];
    const name = stringProp(stop, 'name') ?? '';
    return [
      {
        id: stop.id,
        name,
        place,
        time: stringProp(stop, 'time'),
        way: isWay(stop.props.by) ? stop.props.by : undefined,
        leg: stringProp(stop, 'leg'),
        tone: toneOf(stop.props.tone),
        find: stringProp(stop, 'find') ?? name,
        delay: delays.get(stop.id),
      },
    ];
  });
  const partsOf = (id: string): ReactNode => {
    const stop = fence.nodes.get(id);
    if (stop === undefined || kidsOf(fence.nodes, stop).length === 0) return null;
    return <div className={styles.stack}>{parts(stop.kids)}</div>;
  };
  const title = stringProp(node, 'title') ?? '';
  const broken = parts(kidsOf(fence.nodes, node, 'Broken').map((kid) => kid.id));
  return (
    <div className={styles.withBroken}>
      <RouteMap
        title={title.toLowerCase() === card?.toLowerCase() ? '' : title}
        label={title === '' ? CHAT.genui.route : title}
        stops={stops}
        places={places}
        height={numberProp(node, 'height')}
        areas={areas}
        flat={inPanel}
        parts={partsOf}
        picked={picked}
        onPick={(id) => steps.set(node.id, id)}
        onOpenMaps={openMaps}
      />
      {broken}
    </div>
  );
}
