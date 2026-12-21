import { Check, Clock3 } from 'lucide-react';
import { usePageInView } from 'motion/react';
import { useEffect, useState, type ReactElement } from 'react';

import { fill } from '../../lib/chat-strings';
import { tookText } from '../../lib/images/families';
import { drawnFor, drawnShare, loadingFor, rewritingFor } from '../../lib/images/store';
import { IMAGES } from '../../lib/images/strings';
import type { ImageJob } from '../../lib/images/types';
import styles from './drawing.module.css';

const TICK_MS = 100;
const RING = 2 * Math.PI * 6;
/** A model load takes 16 to 43 s. The ring nears its end at this pace and never reaches it. */
const LOAD_PACE_MS = 24_000;
/** Prompt rewriting (including PE model load on first run) takes ~10 to 35 s. The ring nears its end at this pace and never reaches it. */
const REWRITE_PACE_MS = 22_000;

/** The time now, again every 100 ms while `on` and the page is visible. */
function useNow(on: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  const visible = usePageInView();
  useEffect(() => {
    if (!on || !visible) return;
    let frame = 0;
    let last = 0;
    const loop = (): void => {
      frame = requestAnimationFrame(loop);
      const at = Date.now();
      if (at - last < TICK_MS) return;
      last = at;
      setNow(at);
    };
    loop();
    return () => cancelAnimationFrame(frame);
  }, [on, visible]);
  return now;
}

/** What a run does now, in words. */
export function runLabel(job: ImageJob): string {
  const words = IMAGES.run;
  switch (job.status) {
    case 'waiting':
      return words.waiting;
    case 'loading':
      return words.loading[job.task];
    case 'rewriting':
      return words.rewriting;
    case 'finishing':
      return words.finishing;
    case 'drawing':
      return fill(words.step, { step: Math.min(job.totalSteps, job.step + 1), total: job.totalSteps });
  }
}

function Ring({ share }: { share: number }): ReactElement {
  return (
    <svg className={styles.ring} width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
      <circle className={styles.ringTrack} cx="8" cy="8" r="6" />
      <circle className={styles.ringValue} cx="8" cy="8" r="6" strokeDasharray={`${(share * RING).toFixed(1)} 40`} />
    </svg>
  );
}

export interface RunPillProps {
  job: ImageJob;
  /** Without the time, for a small tile. */
  short?: boolean;
  /** Says the step to assistive tech. One pill of a page does. */
  live?: boolean;
}

/** The label over a drawing: a ring, the step and the time. */
export function RunPill({ job, short = false, live = false }: RunPillProps): ReactElement {
  const now = useNow(job.status !== 'waiting');
  const label = runLabel(job);
  if (job.status === 'waiting') {
    return (
      <span className={styles.pill}>
        <Clock3 size={14} strokeWidth={1.75} aria-hidden="true" />
        {label}
      </span>
    );
  }
  const loadFor = loadingFor(job, now);
  const rewriteFor = rewritingFor(job, now);
  const share =
    loadFor !== null
      ? 1 - Math.exp(-loadFor / LOAD_PACE_MS)
      : rewriteFor !== null
        ? 1 - Math.exp(-rewriteFor / REWRITE_PACE_MS)
        : drawnShare(job, now);
  const drawn = drawnFor(job.id, now);
  const waitMs = loadFor ?? rewriteFor;
  const time =
    waitMs !== null
      ? `${Math.floor(waitMs / 1000)} s`
      : drawn === null
        ? ''
        : drawn < 60_000
          ? `${(drawn / 1000).toFixed(1)} s`
          : tookText(drawn);
  return (
    <span className={styles.pill}>
      <Ring share={Math.min(1, Math.max(0.02, share))} />
      <span aria-live={live ? 'polite' : undefined}>{label}</span>
      {short || time === '' ? null : (
        <span className={styles.pillTime} aria-hidden="true">
          {time}
        </span>
      )}
    </span>
  );
}

/** Shown for a moment over a finished picture. */
export function DonePill({ elapsedMs }: { elapsedMs: number }): ReactElement {
  return (
    <span className={styles.pill} data-done="">
      <Check size={14} strokeWidth={1.75} aria-hidden="true" />
      {tookText(elapsedMs)}
    </span>
  );
}
