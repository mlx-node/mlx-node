import { useEffect, useLayoutEffect, useRef } from 'react';

import { springCoefficients, type SpringPreset } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';

/** Numbers that move together (the corners of a bar, the points of a shape), by the key of their mark. */
export type Vectors = ReadonlyMap<string, readonly number[]>;

export interface SpringsOptions {
  /** The motion preset toward a new target, one with no bounce. */
  spring: SpringPreset;
  /** The preset for the way of a new mark from `born`; without it `spring`. */
  bornSpring?: SpringPreset;
  /** The smallest step worth a frame, in the unit of the vectors. */
  grain: number;
  /** Where a new mark starts; null puts it in its place at once. `first` is true for the marks of the first plot. */
  born?: (key: string, to: readonly number[], first: boolean) => readonly number[] | null;
  /** Where a mark goes when it leaves the target; without it the mark is gone at once. */
  gone?: (key: string, at: readonly number[]) => readonly number[];
  /** Another value puts every mark in its place at once: the plot has another size. */
  jump?: string | number;
  /** Writes the marks. Called after each commit too, because the elements or the size can be new. */
  paint: (shown: Vectors) => void;
  /** Every mark stands in its place after it moved, and the ones that left are gone. */
  onRest?: () => void;
}

interface Body {
  at: number[];
  speed: number[];
  to: readonly number[];
  /** Angular speed of the spring. */
  pace: number;
  leaving?: boolean;
}

function settled(body: Body, grain: number): boolean {
  return body.to.every(
    (to, i) => Math.abs(body.at[i] - to) < grain && Math.abs(body.speed[i]) < grain * Math.max(1, body.pace),
  );
}

/**
 * Springs without overshoot for the marks of one plot, painted outside React. A target that changes on the way keeps the
 * speed, so marks follow a slider without a stop at each step. `target` null waits: nothing moves until it is known.
 * Reduced motion puts everything in its place at once.
 */
export function useSprings(target: Vectors | null, options: SpringsOptions): void {
  const still = useStaticMotion();
  const bodies = useRef(new Map<string, Body>());
  const started = useRef(false);
  const lastJump = useRef(options.jump);
  const frame = useRef(0);
  const latest = useRef(options);

  useLayoutEffect(() => {
    latest.current = options;
    const { born, spring } = options;
    const marks = bodies.current;
    const paint = (): void => {
      latest.current.paint(new Map(Array.from(marks, ([key, body]) => [key, body.at])));
    };
    if (target === null) return;
    const place = still || (started.current && lastJump.current !== options.jump);
    lastJump.current = options.jump;
    const paceOf = (preset: SpringPreset): number => Math.sqrt(springCoefficients(preset).k);
    const pace = paceOf(spring);
    for (const [key, body] of marks) {
      if (target.has(key)) {
        body.leaving = false;
      } else if (place || options.gone === undefined) {
        marks.delete(key);
      } else if (body.leaving !== true) {
        body.to = options.gone(key, body.at);
        body.pace = pace;
        body.leaving = true;
      }
    }
    for (const [key, to] of target) {
      const body = marks.get(key);
      const from = body === undefined ? (born?.(key, to, !started.current) ?? null) : null;
      if (place || (body === undefined && from === null) || (body !== undefined && body.to.length !== to.length)) {
        marks.set(key, { at: [...to], speed: to.map(() => 0), to, pace });
      } else if (body === undefined) {
        marks.set(key, {
          at: [...(from ?? to)],
          speed: to.map(() => 0),
          to,
          pace: paceOf(options.bornSpring ?? spring),
        });
      } else if (to.some((value, i) => value !== body.to[i])) {
        body.to = to;
        body.pace = pace;
      }
    }
    if (target.size > 0) started.current = true;
    const stand = (body: Body): void => {
      if (!settled(body, latest.current.grain)) return;
      body.at = [...body.to];
      body.speed = body.to.map(() => 0);
    };
    marks.forEach(stand);
    paint();

    const isMoving = (): boolean => [...marks.values()].some((body) => !settled(body, latest.current.grain));
    if (frame.current !== 0 || !isMoving()) return;
    let last = performance.now();
    const step = (now: number): void => {
      const dt = Math.max(0, now - last) / 1_000;
      last = Math.max(last, now);
      for (const body of marks.values()) {
        const decay = Math.exp(-body.pace * dt);
        body.to.forEach((to, i) => {
          const away = body.at[i] - to;
          const push = body.speed[i] + body.pace * away;
          body.at[i] = to + (away + push * dt) * decay;
          body.speed[i] = (body.speed[i] - body.pace * push * dt) * decay;
        });
        stand(body);
      }
      paint();
      for (const [key, body] of marks) {
        if (body.leaving === true && settled(body, latest.current.grain)) marks.delete(key);
      }
      if (isMoving()) {
        frame.current = requestAnimationFrame(step);
        return;
      }
      frame.current = 0;
      latest.current.onRest?.();
    };
    frame.current = requestAnimationFrame(step);
  });

  useEffect(
    () => () => {
      cancelAnimationFrame(frame.current);
      frame.current = 0;
    },
    [],
  );
}
