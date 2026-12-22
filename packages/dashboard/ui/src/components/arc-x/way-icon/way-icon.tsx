import {
  Bike,
  Bus,
  CableCar,
  Car,
  CarTaxiFront,
  Footprints,
  Plane,
  Ship,
  TrainFront,
  TrainFrontTunnel,
  TramFront,
  type LucideIcon,
} from 'lucide-react';
import type { ReactElement } from 'react';

import type { Way } from './ways';

const ICONS: Readonly<Record<Way, LucideIcon>> = {
  walk: Footprints,
  bike: Bike,
  car: Car,
  taxi: CarTaxiFront,
  bus: Bus,
  train: TrainFront,
  metro: TrainFrontTunnel,
  tram: TramFront,
  cablecar: CableCar,
  ship: Ship,
  flight: Plane,
};

/** How somebody gets to a place. Hidden from a screen reader: the words beside it say it. */
export function WayIcon({ way, size = 14 }: { way: Way; size?: number }): ReactElement {
  const Icon = ICONS[way];
  return <Icon size={size} strokeWidth={1.75} aria-hidden="true" />;
}
