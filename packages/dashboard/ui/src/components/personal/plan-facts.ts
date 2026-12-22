/** What a proposal card says of a job. */

import { fill } from '../../lib/chat-strings';
import type { JobInput, MonitorTarget } from '../../lib/personal/types';
import type { AgentPlanProps } from '../arc-x/agent-plan/agent-plan';
import { THREAD } from './thread-strings';

/** The whole address, the search words or the folder. */
export function targetWords(target: MonitorTarget | null): string | null {
  switch (target?.type) {
    case undefined:
      return null;
    case 'page':
      return target.lookFor === null
        ? target.url
        : fill(THREAD.plan.lookFor, { url: target.url, words: target.lookFor });
    case 'feed':
      return target.url;
    case 'search':
      return target.query;
    case 'folder':
      return target.path;
  }
}

type Facts = Pick<AgentPlanProps, 'title' | 'task' | 'when' | 'target' | 'reads' | 'tellWhen' | 'stopWhen'>;

/** When it tells, and what is not as usual: with the brief, or in the quiet hours too. */
function tellWords({ kind, tellWhen, delivery, atNight }: JobInput): string {
  const { tells } = THREAD.plan;
  const usual = kind === 'monitor' ? tells.change : kind === 'task' ? tells.end : tells.each;
  const more = [delivery === 'brief' ? tells.brief : '', atNight && kind !== 'reminder' ? tells.night : ''];
  return [tellWhen === '' ? usual : tellWhen, ...more].filter((words) => words !== '').join(', ');
}

export function planFacts(input: JobInput, when: string): Facts {
  const { title, task, reads, stopWhen, target } = input;
  return { title, task, when, target: targetWords(target), reads, tellWhen: tellWords(input), stopWhen };
}
