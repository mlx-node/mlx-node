/** The zoom between a tile of the gallery and the open picture: the box moves from where the picture stood before. */

import { animate } from 'motion/react';

import { motionX } from '../../components/arc-x/motion/motion';

interface Flight {
  key: string;
  from: DOMRect;
  at: number;
}

/** A start older than this belongs to another visit. */
const FRESH_MS = 1_000;

let flight: Flight | null = null;

/** Notes where picture `key` stands now, before the view changes. */
export function takeOff(key: string, node: Element | null): void {
  flight = node === null ? null : { key, from: node.getBoundingClientRect(), at: performance.now() };
}

/** Moves `node` from where picture `key` took off to its own place. Call it in a layout effect. */
export function land(key: string, node: HTMLElement | null): void {
  const start = flight;
  if (start === null || start.key !== key || node === null) return;
  flight = null;
  if (performance.now() - start.at > FRESH_MS) return;
  const to = node.getBoundingClientRect();
  if (to.width === 0 || start.from.width === 0) return;
  node.style.transformOrigin = '0 0';
  node.style.zIndex = '3';
  const move = animate(
    node,
    {
      x: [start.from.left - to.left, 0],
      y: [start.from.top - to.top, 0],
      scaleX: [start.from.width / to.width, 1],
      scaleY: [start.from.height / to.height, 1],
    },
    motionX.spring.travel,
  );
  const clear = (): void => {
    node.style.transformOrigin = '';
    node.style.zIndex = '';
    node.style.transform = '';
  };
  move.then(clear, clear);
}
