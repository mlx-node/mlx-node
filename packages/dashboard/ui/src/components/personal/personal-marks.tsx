import {
  Bell,
  BookMarked,
  Brain,
  CalendarClock,
  CircleAlert,
  Hand,
  History,
  ListChecks,
  NotebookPen,
  Radar,
  Sunrise,
  Undo2,
} from 'lucide-react';
import type { ReactElement } from 'react';

import type { PersonalCall } from '../../lib/personal/tools';
import type { MessageKind } from '../../lib/personal/types';

const look = { size: 14, strokeWidth: 1.75 } as const;

const MARKS: Readonly<Record<string, ReactElement>> = {
  memory: <Brain {...look} />,
  note: <NotebookPen {...look} />,
  forget: <Undo2 {...look} />,
  reminder: <Bell {...look} />,
  task: <ListChecks {...look} />,
  routine: <CalendarClock {...look} />,
  monitor: <Radar {...look} />,
  activity: <History {...look} />,
  skill: <BookMarked {...look} />,
};

const TOOL_MARKS: Readonly<Record<string, string>> = {
  memory_search: 'memory',
  memory_save: 'note',
  memory_forget: 'forget',
  reminder_set: 'reminder',
  task_start: 'task',
  routine_draft: 'routine',
  monitor_draft: 'monitor',
  jobs_list: 'routine',
  job_set: 'routine',
  activity_read: 'activity',
  skill_open: 'skill',
  job_data: 'activity',
};

/** The mark of a call: one for each thing it is about. */
export function personalMark(call: PersonalCall): { key: string; icon: ReactElement } {
  const name = Object.hasOwn(TOOL_MARKS, call.tool) ? TOOL_MARKS[call.tool]! : 'activity';
  return { key: `personal:${name}`, icon: MARKS[name]! };
}

/** The mark of a message: what it came from. */
export const MESSAGE_MARKS: Readonly<Record<MessageKind, ReactElement>> = {
  reminder: MARKS.reminder!,
  routine: MARKS.routine!,
  monitor: MARKS.monitor!,
  task: MARKS.task!,
  brief: <Sunrise {...look} />,
  problem: <CircleAlert {...look} />,
  hello: <Hand {...look} />,
};
