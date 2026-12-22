/** Today: what needs the user, what comes, and what is watched. */

import { nextBriefAt } from '../brief.js';
import { planWords } from '../plan.js';
import type { JobRow, MessageRow, PersonalStore } from '../ports.js';
import { oneLine } from '../prompts.js';
import type { ComingItem, NeedItem, PersonalToday } from '../types.js';
import type { PersonalCore } from './core.js';
import { wireMessage } from './rows.js';

const COMING_MS = 48 * 3_600_000;
const COMING_MAX = 8;
const OPEN_MAX = 500;
const DETAIL_CHARS = 200;
const PROPOSED = 'A change waits for your yes.';

export class TodayDesk {
  constructor(private readonly core: PersonalCore) {}

  today(): PersonalToday {
    const { store } = this.core.live();
    const brief = store
      .messages({ limit: OPEN_MAX, since: this.core.dayStart() })
      .find((message) => message.kind === 'brief');
    return {
      brief: brief === undefined ? null : wireMessage(brief),
      needs: this.needs(),
      comingUp: this.coming(),
      watching: watching(store),
    };
  }

  /** Newest first. Empty while Personal is off. */
  needs(): NeedItem[] {
    const { room, saved } = this.core;
    if (room === null || !saved.on) return [];
    const { now, zone } = this.core.clock();
    const jobs = room.store
      .jobs({ states: ['draft', 'on', 'paused'] })
      .flatMap((job) => jobNeeds(job, planWords(job.plan, now, zone)));
    const messages = room.store.messages({ limit: OPEN_MAX, open: true }).filter((message) => needsUser(message, now));
    return [...jobs, ...messages.map(messageNeed)].sort((a, b) => b.at - a.at);
  }

  /** What comes in the next two days, also the messages that the user put off. */
  coming(): ComingItem[] {
    const end = this.core.now() + COMING_MS;
    return [...this.times(), ...this.putOff()]
      .filter((row) => row.at <= end)
      .sort((a, b) => a.at - b.at)
      .slice(0, COMING_MAX);
  }

  private putOff(): ComingItem[] {
    const { room, saved } = this.core;
    if (room === null || !saved.on) return [];
    return room.store.messages({ limit: OPEN_MAX, later: true }).map(comesBack);
  }

  /** The first of all that comes, however far away. */
  next(): ComingItem | null {
    return this.times()[0] ?? null;
  }

  /** The next time of each job and of the brief, the first one first. A monitor has its own part. */
  private times(): ComingItem[] {
    const { room, saved } = this.core;
    if (room === null || !saved.on) return [];
    const { now, zone } = this.core.clock();
    const rows: ComingItem[] = room.store
      .jobs({ kinds: ['reminder', 'routine', 'task'], states: ['on'] })
      .flatMap(({ id, kind, title, nextAt }) => (nextAt === null ? [] : [{ jobId: id, kind, title, at: nextAt }]));
    const brief = nextBriefAt(saved.settings.brief, now, zone);
    if (brief !== null) rows.push({ jobId: null, kind: 'brief', title: 'Brief', at: brief });
    return rows.filter((row) => !this.isHeld(row)).sort((a, b) => a.at - b.at);
  }

  /** In a pause only reminders and tasks come. */
  private isHeld({ kind, at }: ComingItem): boolean {
    if (!this.core.isPaused() || kind === 'reminder' || kind === 'task') return false;
    const { pausedUntil } = this.core.saved;
    return pausedUntil === null || at < pausedUntil;
  }
}

/** `when`: the plan of the job in words. */
export function jobNeeds(job: JobRow, when: string): NeedItem[] {
  const need = { title: job.title, jobId: job.id, messageId: null };
  if (job.state === 'draft') {
    return [{ ...need, id: `draft:${job.id}`, kind: 'draft', detail: when, at: job.updatedAt }];
  }
  const needs: NeedItem[] = [];
  if (job.proposal !== null) {
    needs.push({ ...need, id: `change:${job.id}`, kind: 'change', detail: PROPOSED, at: job.proposal.at });
  }
  if (job.state === 'paused' && job.problem !== null) {
    needs.push({ ...need, id: `problem:${job.id}`, kind: 'problem', detail: job.problem, at: job.updatedAt });
  }
  return needs;
}

/** Open, and a due reminder, a question, or something with a day to act by that has not passed. */
export function needsUser({ kind, question, actBy }: MessageRow, now: number): boolean {
  return kind === 'reminder' || question !== null || (actBy !== null && actBy > now);
}

export function messageNeed(message: MessageRow): NeedItem {
  return {
    id: `message:${message.id}`,
    kind: 'message',
    title: message.title,
    detail: message.question ?? oneLine(message.text, DETAIL_CHARS),
    at: message.at,
    jobId: message.jobId,
    messageId: message.id,
    asks: message.question !== null,
  };
}

/** What has no job of its own comes back as what it is to the user then: a reminder. */
function comesBack({ id, jobId, kind, title, laterUntil, at }: MessageRow): ComingItem {
  const isWork = kind !== 'problem' && kind !== 'hello';
  return { jobId, kind: isWork ? kind : 'reminder', title, at: laterUntil ?? at, messageId: id };
}

function watching(store: PersonalStore): PersonalToday['watching'] {
  const monitors = store.jobs({ kinds: ['monitor'], states: ['on'] });
  const newest = (times: Array<number | null>): number | null =>
    times.reduce<number | null>((best, at) => (at === null || (best !== null && best >= at) ? best : at), null);
  return {
    count: monitors.length,
    checkedAt: newest(monitors.map((job) => job.checkedAt)),
    changedAt: newest(monitors.map((job) => job.changedAt)),
  };
}
