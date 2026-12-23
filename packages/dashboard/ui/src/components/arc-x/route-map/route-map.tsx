// Adapted from the Arc Pro component offices-map (not MIT); see components/arc/PROVENANCE.md.
import { PresenceContext } from 'motion/react';
import { useId, useState, type ReactElement, type ReactNode } from 'react';

import { InPanel, Panel } from '../panel/panel';
import type { Point } from './labels';
import styles from './route-map.module.css';
import { Sketch } from './sketch';
import { StopCard } from './stop-card';
import { StopStrip } from './stop-strip';
import type { RouteArea, RouteMove, RoutePlace, RouteStop } from './types';

export interface RouteMapProps {
  /** An empty string draws none: `label` names the part. */
  title: string;
  label: string;
  stops: readonly RouteStop[];
  /** The number of a place is its index + 1. */
  places: readonly RoutePlace[];
  /** Of the map, in units of its width; undefined: there is no map. */
  height?: number;
  areas: readonly RouteArea[];
  /** No surface of its own: it stands in a card. */
  flat: boolean;
  /** The parts of the stop on the card. */
  parts: (id: string) => ReactNode;
  /** The stop somebody picked; undefined: the first one shows. */
  picked: string | undefined;
  onPick: (id: string) => void;
  onOpenMaps: (find: string) => void;
}

const placed = (place: RoutePlace): place is RoutePlace & Point => place.x !== undefined && place.y !== undefined;

/** A way with its stops: a map when it is known where they are, a chip for each stop, and a card for the picked one. */
export function RouteMap(props: RouteMapProps): ReactElement {
  const { title, stops, places, height, picked } = props;
  const base = useId();
  const [move, setMove] = useState<RouteMove | null>(null);
  const stop = stops.find(({ id }) => id === picked) ?? stops.at(0);
  const spots = places.filter(placed);
  const mapped = height !== undefined && spots.length === places.length;
  // Stops were here before their map: it opens over them.
  const [waited, setWaited] = useState(false);
  if (!waited && !mapped && stops.length > 0) setWaited(true);

  const pick = (id: string): void => {
    if (id === stop?.id) return;
    setMove((now) => ({ id, serial: (now?.serial ?? 0) + 1 }));
    props.onPick(id);
  };
  const chipId = `${base}stop`;
  const cardId = `${base}card`;

  const body =
    stop === undefined ? null : (
      <div className={styles.body}>
        {mapped ? (
          <Sketch
            stops={stops}
            places={spots}
            height={height}
            areas={props.areas}
            picked={stop.id}
            move={move}
            opens={waited}
            onPick={(id) => {
              pick(id);
              document.getElementById(`${chipId}${id}`)?.focus({ preventScroll: true });
            }}
          />
        ) : null}
        <StopStrip stops={stops} picked={stop.id} chipId={chipId} cardId={cardId} onPick={pick} />
        <StopCard stop={stop} id={cardId} labelledBy={`${chipId}${stop.id}`} onOpenMaps={props.onOpenMaps}>
          {props.parts(stop.id)}
        </StopCard>
      </div>
    );
  // A tab or a stage around this part holds back the entrance of all motion inside it. Lines and places have their own.
  const inside = <PresenceContext.Provider value={null}>{body}</PresenceContext.Provider>;
  if (!props.flat) {
    return (
      <Panel title={title} headingLevel={3} wrap ariaLabel={props.label}>
        {inside}
      </Panel>
    );
  }
  return (
    <section className={styles.flat} aria-label={props.label}>
      {title === '' ? null : <h4 className={styles.title}>{title}</h4>}
      <InPanel.Provider value={true}>{inside}</InPanel.Provider>
    </section>
  );
}
