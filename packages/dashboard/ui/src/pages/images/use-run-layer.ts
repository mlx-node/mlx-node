import { useEffect, useState } from 'react';

import { outcomeOf } from '../../lib/images/store';
import type { ImageJob } from '../../lib/images/types';

export interface RunLayer {
  /** The run to draw over the picture, also for a moment after its end. */
  job: ImageJob | null;
  settling: boolean;
  onSettled: () => void;
}

/** Keeps a run's canvas while its noise resolves into the new picture, and drops it at once after a stop. */
export function useRunLayer(job: ImageJob | null): RunLayer {
  const [layer, setLayer] = useState<ImageJob | null>(job);
  if (job !== null && layer !== job) setLayer(job);
  const ended = job === null && layer !== null ? outcomeOf(layer.id) : undefined;
  const gone = ended !== undefined && ended.kind !== 'done';
  useEffect(() => {
    if (gone) setLayer(null);
  }, [gone]);
  return {
    job: job ?? (gone ? null : layer),
    settling: ended?.kind === 'done',
    onSettled: () => setLayer(null),
  };
}
