import { formatDuration, formatNumber } from './format';
import type { RuntimeProcessLive } from './types';

/** `WHOLE_PROMPT_CAPTURE_BLOCKS` of the server: a cap this high never ends a capture walk before the prompt does. */
export const WHOLE_PROMPT_CAPTURE_BLOCKS = 63_125;

export type DiskCacheSwitch = 'on' | 'off' | 'unknown' | 'no-engine';

export function diskCacheSwitch(process: Pick<RuntimeProcessLive, 'persistPagedCache'> | null): DiskCacheSwitch {
  if (process === null) return 'no-engine';
  if (process.persistPagedCache === null) return 'unknown';
  return process.persistPagedCache ? 'on' : 'off';
}

/**
 * The most one turn's capture walk may write: a limit, not a measured write. The time cap can end a walk early; the
 * next turn's walk picks up what it left. Null when the engine does not say (an older engine, or the cache is off).
 */
export function captureLimitText(capture: RuntimeProcessLive['coldCapture']): string | null {
  if (capture === null) return null;
  const most =
    capture.blocks >= WHOLE_PROMPT_CAPTURE_BLOCKS
      ? 'the whole prompt'
      : `${formatNumber(capture.blocks)} prefix ${capture.blocks === 1 ? 'block' : 'blocks'}`;
  return `Per turn: up to ${most}, ${formatDuration(capture.ms)} cap`;
}
