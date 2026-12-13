/**
 * Whether a sign-in Portato filled worked, guessed from what the page did after its form was submitted: no site says so
 * in a way Portato can read. Pure: MAIN's coordinator (`peek-signin.ts`) records the events and asks again when time
 * alone could change the answer (`verdictWakeAt`).
 *
 * Within {@link VERDICT_WINDOW_MS} of the last submit:
 * - a one-time code form on the login's site shows up: `code`;
 * - else the main document left the submitted path, its frames reported, and for {@link SETTLE_MS} since the first of
 *   the reports that followed none has held a login or code form (the settle may end past the window): `signed-in`;
 * - else the main document came back to the submitted path with a login form: `failed`;
 * - else, once the window is over, `unknown`. Until then, `pending`.
 */

export type VerdictEvent =
  | { t: number; kind: 'submitted' }
  /** `samePath`: the new main document is at the origin and path of the submit. */
  | { t: number; kind: 'navigated'; samePath: boolean }
  /** The page's frames after a report: whether any holds a login form, or a code form on the login's site. */
  | { t: number; kind: 'forms'; login: boolean; code: boolean };

export type Verdict = 'pending' | 'code' | 'signed-in' | 'failed' | 'unknown';

/** How long after a submit the page's moves count toward a verdict. */
export const VERDICT_WINDOW_MS = 15_000;
/** How long a page away from the submitted path must show no login form before it counts as signed in. */
export const SETTLE_MS = 2_000;

type Forms = Extract<VerdictEvent, { kind: 'forms' }>;

interface SinceSubmit {
  /** Every event after the last submit. */
  after: VerdictEvent[];
  /** When the submit's window ends (epoch ms). */
  end: number;
}

function sinceSubmit(events: readonly VerdictEvent[]): SinceSubmit | null {
  let start = -1;
  for (let at = events.length - 1; at >= 0; at -= 1) {
    if (events[at]?.kind === 'submitted') {
      start = at;
      break;
    }
  }
  const submitted = events[start];
  if (submitted === undefined) return null;
  return { after: events.slice(start + 1), end: submitted.t + VERDICT_WINDOW_MS };
}

/** The last navigation of this kind within the window, as an index into `after`; -1 for none. */
function lastNavigation({ after, end }: SinceSubmit, samePath: boolean): number {
  for (let at = after.length - 1; at >= 0; at -= 1) {
    const event = after[at];
    if (event?.kind === 'navigated' && event.samePath === samePath && event.t < end) return at;
  }
  return -1;
}

function reportsAfter(after: readonly VerdictEvent[], from: number): Forms[] {
  return after.slice(from + 1).filter((event): event is Forms => event.kind === 'forms');
}

/**
 * When the page away from the submitted path settles (epoch ms): `SETTLE_MS` after the first of its latest run of
 * reports with no login or code form. Null when it has no such run.
 */
function settlesAt(since: SinceSubmit): number | null {
  const away = lastNavigation(since, false);
  if (away < 0) return null;
  let start: number | null = null;
  for (const report of reportsAfter(since.after, away).reverse()) {
    if (report.login || report.code) break;
    start = report.t;
  }
  return start === null ? null : start + SETTLE_MS;
}

export function signInVerdict(events: readonly VerdictEvent[], now: number): Verdict {
  const since = sinceSubmit(events);
  if (since === null) return 'pending';
  if (since.after.some((event) => event.kind === 'forms' && event.code && event.t < since.end)) return 'code';
  const settled = settlesAt(since);
  if (settled !== null) return now >= settled ? 'signed-in' : 'pending';
  const same = lastNavigation(since, true);
  if (same >= 0 && reportsAfter(since.after, same).at(-1)?.login === true) return 'failed';
  return now >= since.end ? 'unknown' : 'pending';
}

/** When time alone could change a `pending` verdict (epoch ms): a settle ending, or the window ending. Null: never. */
export function verdictWakeAt(events: readonly VerdictEvent[], now: number): number | null {
  const since = sinceSubmit(events);
  if (since === null || signInVerdict(events, now) !== 'pending') return null;
  return settlesAt(since) ?? since.end;
}
