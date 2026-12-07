import { PresenceContext, usePresence } from 'motion/react';
import { useContext, useLayoutEffect, useMemo, type ReactElement, type ReactNode } from 'react';

const joinNothing = (): (() => void) => () => {};

/**
 * A keyed child of AnimatePresence that leaves when its exit's time is up, not when its motion reports the end.
 * Chromium reports a composited fade's end from the GPU thread, which comes seconds late while the GPU is busy (a model
 * answering), and `mode="wait"` holds the next child until then. The motion inside still plays: its parts see the
 * presence without joining it, so this timer is all AnimatePresence waits for. `seconds` is the exit's duration.
 */
export function TimedExit({ seconds, children }: { seconds: number; children: ReactNode }): ReactElement {
  const presence = useContext(PresenceContext);
  const [present, safeToRemove] = usePresence();
  const apart = useMemo(
    () => (presence === null ? null : { ...presence, register: joinNothing, onExitComplete: undefined }),
    [presence],
  );
  useLayoutEffect(() => {
    if (present || safeToRemove === undefined) return;
    const timer = window.setTimeout(safeToRemove, seconds * 1000);
    return () => window.clearTimeout(timer);
  }, [present, safeToRemove, seconds]);
  return <PresenceContext.Provider value={apart}>{children}</PresenceContext.Provider>;
}
