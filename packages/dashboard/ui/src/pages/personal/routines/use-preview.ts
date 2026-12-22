import { useEffect, useRef, useState } from 'react';

import { previewJob } from '../../../lib/personal/api';
import type { JobInput, JobPreview } from '../../../lib/personal/types';

/** One request after a pause in typing: the host looks at the page behind an address. */
export const PREVIEW_PAUSE_MS = 450;
/** A quick look says nothing. */
export const PREVIEW_SLOW_MS = 700;

export interface Preview {
  /** The next times. Those of the last plan stay until the new ones are there. */
  next: readonly number[];
  /** A full sentence when the job cannot work as it is now. */
  problem: string | null;
  /** The host has been looking for a while. */
  isLooking: boolean;
  /** The host did not answer. */
  isFailed: boolean;
}

interface Answer {
  asked: string;
  /** Null: the host did not answer. */
  preview: JobPreview | null;
}

function targetText(input: JobInput): string | null {
  const { target } = input;
  if (target === null) return null;
  if (target.type === 'search') return target.query;
  return target.type === 'folder' ? target.path : target.url;
}

/** What the host says about a form while the user fills it in. Only the answer to the newest one counts. */
export function usePreview(input: JobInput, now: number): Preview {
  const { kind, plan, reads, target } = input;
  // The host does not look at the words of a job, so typing them asks nothing.
  const asked = JSON.stringify({ kind, plan, reads, target });
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [looking, setLooking] = useState<string | null>(null);
  const latest = useRef(input);
  latest.current = input;
  const isFirst = useRef(true);
  // A form that stays open over its first time asks for the next ones.
  const first = answer?.preview?.next[0];
  const isLate = first !== undefined && first <= now && !(plan.type === 'once' && plan.at <= now);
  const isAnswered = answer?.asked === asked && !isLate;

  useEffect(() => {
    if (isAnswered) return;
    const asks = new AbortController();
    let slow: ReturnType<typeof setTimeout> | undefined;
    const ask = async (): Promise<void> => {
      isFirst.current = false;
      slow = setTimeout(() => setLooking(asked), PREVIEW_SLOW_MS);
      const preview = await previewJob(latest.current, asks.signal).catch(() => null);
      clearTimeout(slow);
      if (asks.signal.aborted) return;
      setLooking(null);
      setAnswer({ asked, preview });
    };
    const wait = setTimeout(() => void ask(), isFirst.current ? 0 : PREVIEW_PAUSE_MS);
    return () => {
      clearTimeout(wait);
      clearTimeout(slow);
      asks.abort();
    };
  }, [asked, isAnswered]);

  const isBlank = targetText(input)?.trim() === '';
  const preview = answer?.preview ?? null;
  const next = preview?.next ?? [];
  // With no address yet there is nothing wrong with it: only a plan that cannot work leaves no times.
  const problem = answer?.asked !== asked || (isBlank && next.length > 0) ? null : (preview?.problem ?? null);
  return {
    next,
    problem,
    isLooking: !isAnswered && looking === asked && !isBlank && target !== null,
    isFailed: answer?.asked === asked && preview === null,
  };
}
