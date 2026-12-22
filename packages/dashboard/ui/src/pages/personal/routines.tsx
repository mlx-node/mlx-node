import type { ReactElement } from 'react';

import { Panel } from '../../components/arc-x/panel/panel';
import { useJobs } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { type TimeWords, useTimes } from '../../lib/personal/times';
import { JOB_KINDS, type PersonalJob } from '../../lib/personal/types';
import { Page } from '../../shell/page';
import { LiveList } from './live-list';

function JobRow({ job, times }: { job: PersonalJob; times: TimeWords }): ReactElement {
  const next = job.state === 'on' && job.nextAt !== null ? times.ahead(job.nextAt) : PERSONAL.jobStates[job.state];
  return (
    <li className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-0.5">
      <span className="min-w-0 text-body font-medium">{job.title}</span>
      <span className="text-caption text-secondary tabular-nums">
        {job.when} · {next}
      </span>
      {job.problem === null ? null : <p className="w-full text-caption text-secondary">{job.problem}</p>}
    </li>
  );
}

/** What Personal does by itself, in four groups. */
export default function Routines(): ReactElement {
  const jobs = useJobs();
  const times = useTimes();
  return (
    <Page>
      <LiveList live={jobs} isEmpty={(list) => list.length === 0} empty={PERSONAL.jobs.empty}>
        {(list) =>
          JOB_KINDS.map((kind) => ({ kind, rows: list.filter((job) => job.kind === kind) }))
            .filter(({ rows }) => rows.length > 0)
            .map(({ kind, rows }) => (
              <Panel key={kind} title={PERSONAL.jobGroups[kind]}>
                <ul className="grid gap-3">
                  {rows.map((job) => (
                    <JobRow key={job.id} job={job} times={times} />
                  ))}
                </ul>
              </Panel>
            ))
        }
      </LiveList>
    </Page>
  );
}
