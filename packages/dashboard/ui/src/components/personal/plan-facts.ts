/** What a proposal card says of a job. */

import { fill } from '../../lib/chat-strings';
import type { JobInput, MonitorTarget } from '../../lib/personal/types';
import type { AgentPlanProps } from '../arc-x/agent-plan/agent-plan';
import { placeOf, whenText } from '../arc-x/agent-routines/routine-words';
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

/** When it tells, and what is not as usual: with the brief, or in the quiet hours too. A task tells at its end. */
function tellWords(input: JobInput, isBriefOff: boolean): string {
  const { kind, tellWhen, atNight, plan } = input;
  const { tells } = THREAD.plan;
  const usual =
    kind === 'monitor' ? tells.change : kind === 'task' ? tells.end : plan.type === 'once' ? tells.once : tells.each;
  const place = placeOf(input, isBriefOff);
  const isAlways = kind === 'task' || kind === 'reminder';
  const more = [
    place === 'brief' ? tells.brief : place === 'silent' ? tells.silent : '',
    atNight && !isAlways ? tells.night : '',
  ];
  return [tellWhen === '' ? usual : whenText(tellWhen), ...more].filter((words) => words !== '').join(', ');
}

/** `isBriefOff`: what goes in the brief comes as a message without a notification. */
export function planFacts(input: JobInput, when: string, isBriefOff = false): Facts {
  const { title, task, reads, target, stopWhen, plan } = input;
  return {
    title,
    task,
    when,
    target: targetWords(target),
    reads,
    tellWhen: tellWords(input, isBriefOff),
    stopWhen: stopWhen !== '' ? whenText(stopWhen) : plan.type === 'once' ? THREAD.plan.once : '',
  };
}
