import {
  BellRing,
  CalendarCheck,
  FolderSearch,
  Globe,
  type LucideIcon,
  MoonStar,
  Newspaper,
  Rss,
  TrendingUp,
} from 'lucide-react';

import { emptyRoutineDraft, type RoutineDraft } from '../../../components/arc-x/agent-routines/routine-form';
import { atOf, planFor, retarget } from '../../../components/arc-x/agent-routines/routine-plan';
import type { RoutineKind, RoutineTarget } from '../../../components/arc-x/agent-routines/routine-types';
import { ROUTINES_PAGE } from './routines-strings';

const WORDS = ROUTINES_PAGE.templates;
const MINUTE = 60_000;
/** "Tonight" from here on is the next whole hour. */
const NIGHT = '23:00';

export type TemplateId = keyof typeof WORDS;

export interface Template {
  id: TemplateId;
  icon: LucideIcon;
  kind: RoutineKind;
  label: string;
  note: string;
  draft: (now: number) => RoutineDraft;
  /** Its task ends with a gap to fill. */
  gap?: { task: string; asks: string };
}

const watch =
  (type: RoutineTarget['type']) =>
  (now: number): RoutineDraft =>
    retarget(emptyRoutineDraft('monitor', now), type);

function tonight(now: number): number {
  const night = atOf(now, NIGHT);
  return night - now > MINUTE ? night : planAhead(now);
}

function planAhead(now: number): number {
  const plan = planFor('once', { type: 'every', minutes: 60 }, now);
  return plan.type === 'once' ? plan.at : now;
}

/** `now` and each time of a draft are on this window's clock. */
export const TEMPLATES: readonly Template[] = [
  {
    id: 'reading',
    icon: Newspaper,
    kind: 'routine',
    label: WORDS.reading.label,
    note: WORDS.reading.note,
    gap: WORDS.reading,
    draft: (now) => ({ ...emptyRoutineDraft('routine', now), title: WORDS.reading.title, task: WORDS.reading.task }),
  },
  {
    id: 'review',
    icon: CalendarCheck,
    kind: 'routine',
    label: WORDS.review.label,
    note: WORDS.review.note,
    draft: (now) => {
      const draft = emptyRoutineDraft('routine', now);
      return {
        ...draft,
        title: WORDS.review.title,
        task: WORDS.review.task,
        reads: 'private',
        plan: draft.plan.type === 'week' ? { ...draft.plan, days: ['fri'], time: '16:00' } : draft.plan,
      };
    },
  },
  { id: 'page', icon: Globe, kind: 'monitor', label: WORDS.page.label, note: WORDS.page.note, draft: watch('page') },
  {
    id: 'topic',
    icon: TrendingUp,
    kind: 'monitor',
    label: WORDS.topic.label,
    note: WORDS.topic.note,
    draft: watch('search'),
  },
  {
    id: 'folder',
    icon: FolderSearch,
    kind: 'monitor',
    label: WORDS.folder.label,
    note: WORDS.folder.note,
    draft: watch('folder'),
  },
  { id: 'posts', icon: Rss, kind: 'monitor', label: WORDS.posts.label, note: WORDS.posts.note, draft: watch('feed') },
  {
    id: 'remind',
    icon: BellRing,
    kind: 'reminder',
    label: WORDS.remind.label,
    note: WORDS.remind.note,
    draft: (now) => emptyRoutineDraft('reminder', now),
  },
  {
    id: 'tonight',
    icon: MoonStar,
    kind: 'task',
    label: WORDS.tonight.label,
    note: WORDS.tonight.note,
    gap: WORDS.tonight,
    draft: (now) => ({
      ...emptyRoutineDraft('task', now),
      title: WORDS.tonight.title,
      task: WORDS.tonight.task,
      plan: { type: 'once', at: tonight(now) },
    }),
  },
];
