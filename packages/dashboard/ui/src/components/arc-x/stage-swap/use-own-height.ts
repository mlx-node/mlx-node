import { useEffect, useMemo, useRef, type RefObject } from 'react';

/** On a part while it springs its own height: the box around it is as high as the part, with no spring of its own. */
export const OWN_HEIGHT = 'data-own-height';

/** For the motion element of a part that springs its own height inside a `StageSwap`. */
export function useOwnHeight(): {
  ref: RefObject<HTMLDivElement | null>;
  onAnimationStart: () => void;
  onAnimationComplete: () => void;
} {
  const ref = useRef<HTMLDivElement>(null);
  const frame = useRef(0);
  useEffect(() => () => cancelAnimationFrame(frame.current), []);
  return useMemo(
    () => ({
      ref,
      onAnimationStart: () => {
        cancelAnimationFrame(frame.current);
        ref.current?.setAttribute(OWN_HEIGHT, '');
      },
      // The box reads the last height after this call, in the same frame.
      onAnimationComplete: () => {
        frame.current = requestAnimationFrame(() => ref.current?.removeAttribute(OWN_HEIGHT));
      },
    }),
    [],
  );
}
