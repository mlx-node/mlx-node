/**
 * A limit of time that counts only while the computer is awake. On macOS the timers of Node go on during sleep, so a
 * plain one is over at the wake, whatever was left of it. Here a sleep costs one short step at most.
 */

const STEP_MS = 5_000;

/** Calls `over` once, after `ms` awake. The answer stops it. */
export function awakeTimer(ms: number, over: () => void): () => void {
  let left = ms;
  let timer: ReturnType<typeof setTimeout>;
  const next = (): void => {
    const step = Math.min(left, STEP_MS);
    timer = setTimeout(() => {
      left -= step;
      if (left > 0) next();
      else over();
    }, step);
  };
  next();
  return () => clearTimeout(timer);
}
