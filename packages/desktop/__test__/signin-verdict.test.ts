/**
 * The sign-in verdict over a page's events, as a table, and the times at which only the clock changes it.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  SETTLE_MS,
  signInVerdict,
  type Verdict,
  type VerdictEvent,
  VERDICT_WINDOW_MS,
  verdictWakeAt,
} from '../src/main/signin-verdict.js';

const T0 = 1_000_000;
const submitted = (t = T0): VerdictEvent => ({ t, kind: 'submitted' });
const away = (t: number): VerdictEvent => ({ t, kind: 'navigated', samePath: false });
const back = (t: number): VerdictEvent => ({ t, kind: 'navigated', samePath: true });
const forms = (t: number, login: boolean, code = false): VerdictEvent => ({ t, kind: 'forms', login, code });
const END = T0 + VERDICT_WINDOW_MS;

const TABLE: Array<[string, VerdictEvent[], number, Verdict]> = [
  ['no submit yet', [forms(T0, true)], END + 1, 'pending'],
  ['a submit and nothing else, within the window', [submitted()], T0 + 1_000, 'pending'],
  ['a submit and nothing else, once the window is over', [submitted()], END, 'unknown'],
  ['a code form after the submit', [submitted(), forms(T0 + 300, false, true)], T0 + 300, 'code'],
  ['a code form on the next page', [submitted(), away(T0 + 200), forms(T0 + 400, false, true)], T0 + 400, 'code'],
  ['a code form past the window does not count', [submitted(), forms(END, false, true)], END, 'unknown'],
  [
    'away with no login form, not yet settled',
    [submitted(), away(T0 + 200), forms(T0 + 400, false)],
    T0 + 400 + SETTLE_MS - 1,
    'pending',
  ],
  [
    'away with no login form, settled',
    [submitted(), away(T0 + 200), forms(T0 + 400, false)],
    T0 + 400 + SETTLE_MS,
    'signed-in',
  ],
  [
    'away, settled only after the window ends',
    [submitted(), away(END - 500), forms(END - 400, false)],
    END + 1,
    'pending',
  ],
  [
    'away, and the settle ends past the window',
    [submitted(), away(END - 500), forms(END - 400, false)],
    END - 400 + SETTLE_MS,
    'signed-in',
  ],
  ['away, with no report from the new page', [submitted(), away(T0 + 200)], END, 'unknown'],
  [
    'away, but a login form shows up there',
    [submitted(), away(T0 + 200), forms(T0 + 400, false), forms(T0 + 900, true)],
    END,
    'unknown',
  ],
  [
    'away, a login form, then none again: the settle starts at the first report with none',
    [submitted(), away(T0 + 200), forms(T0 + 400, true), forms(T0 + 900, false)],
    T0 + 900 + SETTLE_MS - 1,
    'pending',
  ],
  [
    'away, a login form, then none again, settled',
    [submitted(), away(T0 + 200), forms(T0 + 400, true), forms(T0 + 900, false), forms(T0 + 1_500, false)],
    T0 + 900 + SETTLE_MS,
    'signed-in',
  ],
  ['away after the window does not count', [submitted(), away(END), forms(END + 10, false)], END + 10_000, 'unknown'],
  ['back to the same path with a login form', [submitted(), back(T0 + 200), forms(T0 + 400, true)], T0 + 400, 'failed'],
  ['back to the same path with no login form', [submitted(), back(T0 + 200), forms(T0 + 400, false)], END, 'unknown'],
  ['back to the same path with no report yet', [submitted(), back(T0 + 200)], T0 + 300, 'pending'],
  [
    'away and settled beats back with a login form',
    [submitted(), back(T0 + 100), forms(T0 + 150, true), away(T0 + 200), forms(T0 + 300, false)],
    T0 + 300 + SETTLE_MS,
    'signed-in',
  ],
  [
    'a login form on the same page with no navigation is not a failure',
    [submitted(), forms(T0 + 200, true)],
    END,
    'unknown',
  ],
  [
    'only the last submit counts',
    [submitted(T0 - 20_000), back(T0 - 19_000), forms(T0 - 18_900, true), submitted()],
    T0 + 100,
    'pending',
  ],
];

describe('signInVerdict', () => {
  for (const [name, events, now, verdict] of TABLE) {
    it(name, () => {
      expect(signInVerdict(events, now)).toBe(verdict);
    });
  }

  it('waits for a settle or the window end, and for nothing once it has a verdict', () => {
    expect(verdictWakeAt([forms(T0, true)], T0)).toBeNull();
    expect(verdictWakeAt([submitted()], T0)).toBe(END);
    expect(verdictWakeAt([submitted(), away(T0 + 200), forms(T0 + 400, false)], T0 + 400)).toBe(T0 + 400 + SETTLE_MS);
    expect(verdictWakeAt([submitted(), forms(T0 + 300, false, true)], T0 + 300)).toBeNull();
    expect(verdictWakeAt([submitted()], END)).toBeNull();
  });
});

describe('a watcher that asks again when the clock alone could change the verdict', () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'], now: T0 });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  type Untimed = { [K in VerdictEvent['kind']]: Omit<Extract<VerdictEvent, { kind: K }>, 't'> }[VerdictEvent['kind']];

  /** Records events at the fake clock and asks again at each wake time; the verdicts it reached, in order. */
  function watcher() {
    const events: VerdictEvent[] = [];
    const verdicts: Verdict[] = [];
    let timer: ReturnType<typeof setTimeout> | null = null;
    const judge = (): void => {
      if (timer !== null) clearTimeout(timer);
      timer = null;
      const now = Date.now();
      const verdict = signInVerdict(events, now);
      if (verdict !== 'pending') {
        verdicts.push(verdict);
        return;
      }
      const at = verdictWakeAt(events, now);
      if (at !== null) timer = setTimeout(judge, at - now);
    };
    return {
      verdicts,
      add(event: Untimed): void {
        events.push({ ...event, t: Date.now() });
        judge();
      },
    };
  }

  it('reaches signed-in when the new page stays free of a login form for the settle', () => {
    const watch = watcher();
    watch.add({ kind: 'submitted' });
    vi.advanceTimersByTime(300);
    watch.add({ kind: 'navigated', samePath: false });
    vi.advanceTimersByTime(200);
    watch.add({ kind: 'forms', login: false, code: false });
    vi.advanceTimersByTime(SETTLE_MS - 1);
    expect(watch.verdicts).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(watch.verdicts).toEqual(['signed-in']);
    vi.advanceTimersByTime(VERDICT_WINDOW_MS);
    expect(watch.verdicts).toEqual(['signed-in']);
  });

  it('does not reach signed-in when a login form comes back before the settle ends', () => {
    const watch = watcher();
    watch.add({ kind: 'submitted' });
    watch.add({ kind: 'navigated', samePath: false });
    watch.add({ kind: 'forms', login: false, code: false });
    vi.advanceTimersByTime(SETTLE_MS - 500);
    watch.add({ kind: 'forms', login: true, code: false });
    vi.advanceTimersByTime(VERDICT_WINDOW_MS - SETTLE_MS + 499);
    expect(watch.verdicts).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(watch.verdicts).toEqual(['unknown']);
  });

  it('gives unknown once the window ends with nothing to read', () => {
    const watch = watcher();
    watch.add({ kind: 'submitted' });
    vi.advanceTimersByTime(VERDICT_WINDOW_MS - 1);
    expect(watch.verdicts).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(watch.verdicts).toEqual(['unknown']);
  });
});
