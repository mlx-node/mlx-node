import type { UiTone } from '@mlx-node/genui/types';

import type { Way } from '../way-icon/ways';
import type { Point } from './labels';

export interface RouteStop {
  id: string;
  name: string;
  /** Index into the places: a place that is visited twice has two stops. */
  place: number;
  /** Any short text: "09:00–10:30". */
  time?: string;
  /** How somebody gets here from the stop before, and how long that takes. */
  way?: Way;
  leg?: string;
  /** The color of the time and of the edge of the circle. It is not read aloud. */
  tone: UiTone;
  /** What a map app searches for. */
  find: string;
  /** Seconds until it comes in; undefined: it stands there. */
  delay?: number;
}

/** In units of the map's width, y down. No position: there is no map. */
export interface RoutePlace extends Partial<Point> {
  name: string;
}

export interface RouteArea {
  kind: 'water' | 'park';
  name?: string;
  shape: readonly Point[];
}

/** A stop somebody picked: `serial` tells one press from the next. */
export interface RouteMove {
  id: string;
  serial: number;
}
