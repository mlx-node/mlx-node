import { useCallback, useMemo } from 'react';
import { useSearchParams } from 'react-router-dom';

import { JOB_KINDS, type JobKind } from '../../../lib/personal/types';

export type JobFilter = 'all' | JobKind;
export const JOB_FILTERS: readonly JobFilter[] = ['all', ...JOB_KINDS];

export interface JobsShown {
  filter: JobFilter;
  /** The open row. */
  openId: string | null;
  /** The open row shows its form. */
  isEdited: boolean;
}

/** What the page shows is in its address, so a link opens a job and Reload keeps it open. */
export function useJobsAddress(): [JobsShown, (change: Partial<JobsShown>) => void] {
  const [params, setParams] = useSearchParams();
  const shown = useMemo<JobsShown>(() => {
    const openId = params.get('j');
    return {
      filter: JOB_FILTERS.find((value) => value === params.get('show')) ?? 'all',
      openId,
      isEdited: openId !== null && params.get('edit') === '1',
    };
  }, [params]);
  const change = useCallback(
    (part: Partial<JobsShown>): void => {
      const { filter, openId, isEdited } = { ...shown, ...part };
      const next = new URLSearchParams();
      if (filter !== 'all') next.set('show', filter);
      if (openId !== null) next.set('j', openId);
      if (openId !== null && isEdited) next.set('edit', '1');
      setParams(
        (before) => {
          const all = new URLSearchParams(before);
          for (const name of ['show', 'j', 'edit']) all.delete(name);
          for (const [name, value] of next) all.set(name, value);
          return all;
        },
        { replace: true },
      );
    },
    [shown, setParams],
  );
  return [shown, change];
}
