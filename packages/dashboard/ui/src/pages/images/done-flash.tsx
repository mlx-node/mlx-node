import { useEffect, useState, type ReactElement } from 'react';

import { runOf } from '../../lib/images/store';
import type { ImageRecord } from '../../lib/images/types';
import { DonePill } from './run-pill';

const SHOWN_MS = 2_600;

/** The time a new picture took, for a moment after it is done. */
export function DoneFlash({ record }: { record: ImageRecord }): ReactElement | null {
  const at = runOf(record.id)?.at ?? null;
  const [over, setOver] = useState<string | null>(null);
  const left = at === null ? 0 : SHOWN_MS - (Date.now() - at);
  const shown = left > 0 && over !== record.id && record.elapsedMs !== null;
  useEffect(() => {
    if (!shown) return;
    const timer = setTimeout(() => setOver(record.id), left);
    return () => clearTimeout(timer);
    // `left` shrinks with every render; the timer runs from the first one.
  }, [shown, record.id]);
  return shown && record.elapsedMs !== null ? <DonePill elapsedMs={record.elapsedMs} /> : null;
}
