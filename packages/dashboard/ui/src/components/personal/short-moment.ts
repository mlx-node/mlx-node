import type { TimeWords } from '../../lib/personal/times';

/** The clock alone today: "17:00". Else with its day: "tomorrow 08:00". */
export function shortMoment(at: number, times: Pick<TimeWords, 'now' | 'date' | 'clock' | 'moment'>): string {
  return times.date(at) === times.date(times.now) ? times.clock(at) : times.moment(at);
}
