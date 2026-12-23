/** The notice router: the "Where" table of docs/notifications.md, row by row, and what makes a notice go away. */

import type { Notice, NoticeViewers } from '@mlx-node/dashboard';
import { describe, expect, it, vi } from 'vite-plus/test';

import * as dashboard from '../../dashboard/src/notices/types.js';
import {
  AWAY_IDLE_MS,
  createNoticeRouter,
  END_FRESH_MS,
  IMAGES_SUBJECT,
  MIN_WORK_MS,
  type NoticeRouterDeps,
  PHONE_AFTER_MS,
  POLL_MS,
  type SystemNotice,
  TELL_PREFIX,
  TELLS_HELD_SUBJECT,
} from '../src/main/notices.js';
import type { NotificationSettings } from '../src/main/settings.js';
import type { OpenTarget } from '../src/main/window-policy.js';
import { PERSONAL_SUBJECT, type PushTarget } from '../src/remote/push-types.js';

const CONV = 'conv-1';
const PHONE: PushTarget = { deviceId: 'phone', needsPerson: true, finished: true, tells: 'words' };

interface Shown {
  notice: SystemNotice;
  up: boolean;
}

let minted = 0;

function harness(overrides: Partial<NoticeRouterDeps> = {}) {
  const fake = {
    now: 1_000_000,
    /** When the person last touched the computer. */
    touched: 1_000_000,
    focused: false,
    page: '/' as string | null,
    ownApp: true,
    running: true,
    settings: { needs: true, finished: true, tells: 'words', sound: 'needs' } as NotificationSettings,
    phones: [PHONE],
    shown: [] as Shown[],
    windows: 0,
    opened: [] as OpenTarget[],
    answers: [] as string[],
    /** Whether a Control Panel takes an answer; a test can hold it back. */
    takes: () => Promise.resolve(true),
    sent: [] as string[],
    withdrawn: [] as string[],
    errors: [] as unknown[],
    timers: [] as Array<{ at: number; fn: () => void }>,
  };
  const router = createNoticeRouter({
    settings: () => fake.settings,
    ownApp: () => fake.ownApp,
    windowFocused: () => fake.focused,
    windowPage: () => fake.page,
    running: () => fake.running,
    idleSeconds: () => Math.floor((fake.now - fake.touched) / 1000),
    notify: (notice) => {
      const shown: Shown = { notice, up: true };
      fake.shown.push(shown);
      return {
        close: () => {
          shown.up = false;
        },
      };
    },
    show: () => {
      fake.windows += 1;
    },
    open: (target) => fake.opened.push(target),
    answer: (messageId, answer) => {
      fake.answers.push(`${answer} ${messageId}`);
      return fake.takes();
    },
    push: {
      targets: () => fake.phones,
      send: (deviceId, notice) => fake.sent.push(`${deviceId} ${notice.id}`),
      withdraw: (deviceId, notice) => fake.withdrawn.push(`${deviceId} ${notice.id}`),
    },
    now: () => fake.now,
    delay: (fn, ms) => {
      const timer = { at: fake.now + ms, fn };
      fake.timers.push(timer);
      return () => {
        fake.timers = fake.timers.filter((other) => other !== timer);
      };
    },
    report: (error) => fake.errors.push(error),
    ...overrides,
  });

  function notice(fields: Partial<Notice>): Notice {
    minted += 1;
    return {
      id: `n${minted}`,
      subject: CONV,
      kind: 'permission',
      needsPerson: true,
      mode: 'work',
      title: 'Fix the build',
      body: 'Wants to run a command.',
      at: fake.now,
      tookMs: null,
      fromPeer: false,
      ...fields,
    };
  }

  function show(fields: Partial<Notice>): Notice {
    const made = notice(fields);
    router.event({ op: 'show', notice: made });
    return made;
  }

  return {
    fake,
    router,
    request: (fields: Partial<Notice> = {}) => show(fields),
    end: (fields: Partial<Notice> = {}) => show({ kind: 'done', needsPerson: false, tookMs: 60_000, ...fields }),
    /** A reminder of Personal. */
    tell: (fields: Partial<Notice> = {}) =>
      show({
        subject: 'tell:m1',
        kind: 'tell',
        mode: null,
        title: 'Reminder',
        body: 'Call the dentist',
        fixed: 'A reminder is due',
        ...fields,
      }),
    viewers: (viewers: Partial<NoticeViewers>) =>
      router.event({ op: 'viewers', viewers: { local: [], peer: [], ...viewers } }),
    withdraw: ({ subject, id }: Notice) => router.event({ op: 'withdraw', subject, id }),
    focus: (focused: boolean) => {
      fake.focused = focused;
      router.windowChanged();
    },
    /** Time goes on, with the person at the computer or not. */
    advance: (ms: number, hands: 'busy' | 'idle' = 'busy') => {
      const until = fake.now + ms;
      for (;;) {
        const next = fake.timers.filter((timer) => timer.at <= until).sort((a, b) => a.at - b.at)[0];
        if (next === undefined) break;
        fake.timers = fake.timers.filter((timer) => timer !== next);
        fake.now = next.at;
        if (hands === 'busy') fake.touched = fake.now;
        next.fn();
      }
      fake.now = until;
      if (hands === 'busy') fake.touched = fake.now;
    },
    /** Nobody touched the computer for long enough. */
    leave: () => {
      fake.touched = fake.now - AWAY_IDLE_MS;
    },
    /** The ids of the system notifications that are up. */
    up: () => fake.shown.filter((shown) => shown.up).map((shown) => shown.notice.id),
  };
}

describe('where a notice is told', () => {
  it('a subject on a paired device: nowhere, also when the person is away', () => {
    const h = harness();
    h.viewers({ peer: [CONV] });
    h.request();
    h.end();
    h.leave();
    h.request({ subject: CONV });
    expect(h.fake.shown).toEqual([]);
    expect(h.fake.sent).toEqual([]);
    expect(h.fake.timers).toEqual([]);
  });

  it('a subject the person looks at: an end is told nowhere, a request goes to the phone once they are away', () => {
    const h = harness();
    h.fake.focused = true;
    h.viewers({ local: [CONV] });
    h.end();
    h.advance(AWAY_IDLE_MS * 2, 'idle');
    expect(h.fake.shown).toEqual([]);
    expect(h.fake.sent).toEqual([]);

    h.fake.touched = h.fake.now;
    const asked = h.request();
    h.advance(PHONE_AFTER_MS * 2);
    expect(h.fake.sent).toEqual([]);
    h.advance(AWAY_IDLE_MS + POLL_MS, 'idle');
    expect(h.fake.shown).toEqual([]);
    expect(h.fake.sent).toEqual([`phone ${asked.id}`]);
  });

  it('a request with the computer in use: here now, at the phone after three minutes', () => {
    const h = harness();
    const asked = h.request();
    expect(h.up()).toEqual([asked.id]);
    h.advance(PHONE_AFTER_MS - 1);
    expect(h.fake.sent).toEqual([]);
    h.advance(1);
    expect(h.fake.sent).toEqual([`phone ${asked.id}`]);
    h.advance(PHONE_AFTER_MS);
    expect(h.fake.sent).toHaveLength(1);
    expect(h.fake.shown).toHaveLength(1);
  });

  it('a request with the computer in use: at the phone sooner once the person is away', () => {
    const h = harness();
    const asked = h.request();
    h.advance(AWAY_IDLE_MS - 1, 'idle');
    expect(h.fake.sent).toEqual([]);
    h.advance(POLL_MS, 'idle');
    expect(h.fake.sent).toEqual([`phone ${asked.id}`]);
  });

  it('a request with nobody there: here and at the phone now', () => {
    const h = harness();
    h.leave();
    const asked = h.request();
    expect(h.up()).toEqual([asked.id]);
    expect(h.fake.sent).toEqual([`phone ${asked.id}`]);
    expect(h.fake.timers).toEqual([]);
  });

  it('an end with the computer in use: here if the work took long, at the phone once the person is away', () => {
    const h = harness();
    h.end({ subject: 'short', tookMs: MIN_WORK_MS - 1 });
    const long = h.end({ subject: 'long', tookMs: MIN_WORK_MS });
    expect(h.up()).toEqual([long.id]);
    h.advance(PHONE_AFTER_MS);
    expect(h.fake.sent).toEqual([]);
    h.advance(AWAY_IDLE_MS + POLL_MS, 'idle');
    expect(h.fake.sent).toHaveLength(2);
  });

  it('a problem and a download are told here however short they were', () => {
    const h = harness();
    const failed = h.end({ kind: 'failed', tookMs: 10 });
    const download = h.end({ kind: 'download', subject: 'download:1', mode: null, tookMs: 10 });
    expect(h.up()).toEqual([failed.id, download.id]);
  });

  it('an end that is not fresh stays off the phone', () => {
    const h = harness();
    h.end();
    h.advance(END_FRESH_MS);
    expect(h.fake.timers).toHaveLength(1);
    h.advance(POLL_MS);
    expect(h.fake.timers).toEqual([]);
    h.router.locked();
    expect(h.fake.sent).toEqual([]);
  });

  it('an end with nobody there: here and at the phone now, however short', () => {
    const h = harness();
    h.leave();
    const done = h.end({ tookMs: 10 });
    expect(h.up()).toEqual([done.id]);
    expect(h.fake.sent).toEqual([`phone ${done.id}`]);
  });

  it('a conversation led by a paired device: the phone now, here only a request', () => {
    const h = harness();
    const asked = h.request({ fromPeer: true });
    const done = h.end({ subject: 'conv-2', fromPeer: true });
    expect(h.up()).toEqual([asked.id]);
    expect(h.fake.sent).toEqual([`phone ${asked.id}`, `phone ${done.id}`]);
  });

  it('a conversation led by a paired device, left open in the window here: the phone still gets it', () => {
    const h = harness();
    h.fake.focused = true;
    h.viewers({ local: [CONV] });
    const done = h.end({ fromPeer: true });
    const asked = h.request({ fromPeer: true });
    expect(h.fake.shown).toEqual([]);
    expect(h.fake.sent).toEqual([`phone ${done.id}`, `phone ${asked.id}`]);
  });
});

describe('looking at a subject', () => {
  it.each<[string, (h: ReturnType<typeof harness>) => void]>([
    ['the window has no focus', (h) => (h.fake.focused = false)],
    ['the window shows another computer', (h) => (h.fake.ownApp = false)],
    ['the Control Panel does not run', (h) => (h.fake.running = false)],
    ['another subject is open', (h) => h.viewers({ local: ['conv-2'] })],
    ['nobody is at the computer', (h) => h.leave()],
  ])('is not so when %s', (_name, change) => {
    const h = harness();
    h.fake.focused = true;
    h.viewers({ local: [CONV] });
    change(h);
    const done = h.end();
    expect(h.up()).toEqual([done.id]);
  });

  it('needs only a focused window for a download', () => {
    const h = harness();
    h.fake.focused = true;
    h.end({ kind: 'download', subject: 'download:1', mode: null });
    expect(h.fake.shown).toEqual([]);
  });

  it('that gets the focus takes the notification away, and an end is over for the phone too', () => {
    const h = harness();
    h.viewers({ local: [CONV] });
    h.end();
    expect(h.up()).toHaveLength(1);
    expect(h.fake.timers).toHaveLength(1);
    h.focus(true);
    expect(h.up()).toEqual([]);
    expect(h.fake.timers).toEqual([]);
    h.focus(false);
    h.router.locked();
    expect(h.fake.sent).toEqual([]);
    expect(h.fake.shown).toHaveLength(1);
  });

  it('that is opened in the focused window takes the notification away', () => {
    const h = harness();
    h.fake.focused = true;
    h.end();
    expect(h.up()).toHaveLength(1);
    h.viewers({ local: [CONV] });
    expect(h.up()).toEqual([]);
  });

  it('the pictures, on the Images page only', () => {
    const h = harness();
    const pictures = { kind: 'picture', subject: IMAGES_SUBJECT, mode: null } as const;
    h.fake.focused = true;
    h.fake.page = '/images';
    h.end(pictures);
    expect(h.fake.shown).toEqual([]);
    h.fake.page = '/chat';
    h.end(pictures);
    expect(h.up()).toHaveLength(1);
    h.fake.page = '/images';
    h.router.windowChanged();
    expect(h.up()).toEqual([]);
  });

  it('that was in front all the time takes the notification away once the person is back', () => {
    const h = harness({ push: undefined });
    h.fake.focused = true;
    h.viewers({ local: [CONV] });
    h.advance(AWAY_IDLE_MS, 'idle');
    h.end();
    h.advance(POLL_MS * 2, 'idle');
    expect(h.up()).toHaveLength(1);
    h.advance(POLL_MS);
    expect(h.up()).toEqual([]);
    expect(h.fake.timers).toEqual([]);
  });

  it('keeps a request off the phone while the person is there, and lets it go once they are away', () => {
    const h = harness();
    h.viewers({ local: [CONV] });
    const asked = h.request();
    h.focus(true);
    expect(h.up()).toEqual([]);
    h.focus(false);
    h.advance(PHONE_AFTER_MS * 2);
    expect(h.fake.shown).toHaveLength(1);
    expect(h.fake.sent).toEqual([]);
    h.router.locked();
    expect(h.fake.sent).toEqual([`phone ${asked.id}`]);
  });
});

describe('a subject on a paired device', () => {
  it('ends an end notice', () => {
    const h = harness();
    h.end();
    h.viewers({ peer: [CONV] });
    expect(h.up()).toEqual([]);
    h.viewers({});
    h.router.locked();
    expect(h.fake.shown).toHaveLength(1);
    expect(h.fake.sent).toEqual([]);
  });

  it('lets a request wait, and the table holds again once no device shows it', () => {
    const h = harness();
    h.viewers({ peer: [CONV] });
    const asked = h.request();
    h.advance(PHONE_AFTER_MS);
    expect(h.fake.shown).toEqual([]);
    expect(h.fake.sent).toEqual([]);
    h.viewers({});
    expect(h.up()).toEqual([asked.id]);
    expect(h.fake.sent).toEqual([`phone ${asked.id}`]);
  });
});

describe('a notice that is over', () => {
  it('takes a request back from this computer and from the phones that got it', () => {
    const h = harness();
    h.fake.phones = [PHONE, { deviceId: 'quiet', needsPerson: false, finished: true, tells: 'off' }];
    h.leave();
    const asked = h.request();
    h.withdraw(asked);
    expect(h.up()).toEqual([]);
    expect(h.fake.withdrawn).toEqual([`phone ${asked.id}`]);
  });

  it('tells a phone nothing about a request answered before its three minutes', () => {
    const h = harness();
    const asked = h.request();
    h.advance(PHONE_AFTER_MS - 1_000);
    h.withdraw(asked);
    expect(h.fake.timers).toEqual([]);
    h.advance(PHONE_AFTER_MS);
    expect(h.up()).toEqual([]);
    expect(h.fake.sent).toEqual([]);
    expect(h.fake.withdrawn).toEqual([]);
  });

  it('leaves an end on the phone', () => {
    const h = harness();
    h.leave();
    h.withdraw(h.end());
    expect(h.up()).toEqual([]);
    expect(h.fake.sent).toHaveLength(1);
    expect(h.fake.withdrawn).toEqual([]);
  });

  it('is not the one that took its place', () => {
    const h = harness();
    const first = h.request();
    const second = h.request();
    h.withdraw(first);
    expect(h.up()).toEqual([second.id]);
  });

  it('gives its place to the next one of the subject, and a phone keeps the next one only', () => {
    const h = harness();
    h.fake.phones = [PHONE, { deviceId: 'requests', needsPerson: true, finished: false, tells: 'off' }];
    h.leave();
    const asked = h.request();
    const done = h.end();
    expect(h.up()).toEqual([done.id]);
    expect(h.fake.sent).toEqual([`phone ${asked.id}`, `requests ${asked.id}`, `phone ${done.id}`]);
    expect(h.fake.withdrawn).toEqual([`requests ${asked.id}`]);
  });

  it('is told once, also when it comes twice', () => {
    const h = harness();
    h.leave();
    const asked = h.request();
    h.router.event({ op: 'show', notice: { ...asked } });
    h.router.locked();
    h.router.unlocked();
    h.focus(false);
    expect(h.fake.shown).toHaveLength(1);
    expect(h.fake.sent).toHaveLength(1);
  });

  it.each<[string, (h: ReturnType<typeof harness>) => void]>([
    ['the Control Panel ends', (h) => h.router.childGone()],
    ['the app quits', (h) => h.router.dispose()],
  ])('when %s: every notice goes, and the poll with it', (_name, over) => {
    const h = harness();
    h.fake.phones = [PHONE, { deviceId: 'late', needsPerson: true, finished: true, tells: 'off' }];
    h.leave();
    const asked = h.request();
    h.fake.touched = h.fake.now;
    h.end({ subject: 'conv-2' });
    expect(h.fake.timers).toHaveLength(1);
    over(h);
    expect(h.up()).toEqual([]);
    expect(h.fake.withdrawn).toEqual([`phone ${asked.id}`, `late ${asked.id}`]);
    expect(h.fake.timers).toEqual([]);
  });

  it('the viewers are gone with the Control Panel', () => {
    const h = harness();
    h.viewers({ peer: [CONV] });
    h.router.childGone();
    const asked = h.request();
    expect(h.up()).toEqual([asked.id]);
  });

  it('nothing is told after the quit', () => {
    const h = harness();
    h.router.dispose();
    h.request();
    h.router.locked();
    expect(h.fake.shown).toEqual([]);
    expect(h.fake.sent).toEqual([]);
  });
});

describe('away', () => {
  it('starts with the lock, and the unlock ends it', () => {
    const h = harness();
    const asked = h.request();
    h.router.locked();
    expect(h.fake.sent).toEqual([`phone ${asked.id}`]);
    expect(h.fake.timers).toEqual([]);
    h.router.unlocked();
    h.request({ subject: 'conv-2' });
    expect(h.fake.sent).toHaveLength(1);
  });

  it.each<[string, () => number]>([
    [
      'throws',
      () => {
        throw new Error('not supported');
      },
    ],
    ['is no number', () => Number.NaN],
  ])('needs an idle time: when it %s, the computer is in use', (_name, idleSeconds) => {
    const h = harness({ idleSeconds });
    const asked = h.request();
    h.advance(PHONE_AFTER_MS - 1, 'idle');
    expect(h.fake.sent).toEqual([]);
    h.advance(1, 'idle');
    expect(h.fake.sent).toEqual([`phone ${asked.id}`]);
    expect(h.fake.errors).toEqual([]);
  });
});

describe('the poll', () => {
  it('runs every 15 seconds while a notice waits for a phone, once for all notices', () => {
    const h = harness();
    h.request();
    h.request({ subject: 'conv-2' });
    expect(h.fake.timers).toEqual([expect.objectContaining({ at: h.fake.now + POLL_MS })]);
    h.advance(POLL_MS);
    expect(h.fake.timers).toEqual([expect.objectContaining({ at: h.fake.now + POLL_MS })]);
    h.advance(PHONE_AFTER_MS);
    expect(h.fake.sent).toHaveLength(2);
    expect(h.fake.timers).toEqual([]);
  });

  it.each<[string, PushTarget[]]>([
    ['there is no phone', []],
    ['no phone wants it', [{ deviceId: 'phone', needsPerson: false, finished: true, tells: 'words' }]],
  ])('does not run when %s', (_name, phones) => {
    const h = harness();
    h.fake.phones = phones;
    h.request();
    expect(h.up()).toHaveLength(1);
    expect(h.fake.timers).toEqual([]);
  });

  it('does not run without a sender', () => {
    const h = harness({ push: undefined });
    const asked = h.request();
    h.router.locked();
    h.withdraw(asked);
    expect(h.fake.shown).toHaveLength(1);
    expect(h.fake.timers).toEqual([]);
    expect(h.fake.errors).toEqual([]);
  });
});

describe('switches', () => {
  it('of this computer hold back what they name, and change nothing for a phone', () => {
    const h = harness();
    h.leave();
    h.fake.settings = { needs: false, finished: true, tells: 'off', sound: 'needs' };
    h.request({ subject: 'a' });
    const done = h.end({ subject: 'b' });
    expect(h.up()).toEqual([done.id]);
    h.fake.settings = { needs: true, finished: false, tells: 'off', sound: 'needs' };
    const asked = h.request({ subject: 'c' });
    h.end({ subject: 'd', kind: 'failed' });
    expect(h.up()).toEqual([done.id, asked.id]);
    expect(h.fake.sent).toHaveLength(4);
  });

  it('that change count for the next notice', () => {
    const h = harness();
    h.fake.settings = { ...h.fake.settings, needs: false };
    h.request({ subject: 'a' });
    h.fake.settings = { ...h.fake.settings, needs: true };
    h.focus(false);
    expect(h.fake.shown).toEqual([]);
    h.request({ subject: 'b' });
    expect(h.fake.shown).toHaveLength(1);
  });

  it('of two phones are their own', () => {
    const h = harness();
    h.fake.phones = [
      { deviceId: 'requests', needsPerson: true, finished: false, tells: 'off' },
      { deviceId: 'ends', needsPerson: false, finished: true, tells: 'off' },
    ];
    h.leave();
    const asked = h.request({ subject: 'a' });
    const done = h.end({ subject: 'b' });
    expect(h.fake.sent).toEqual([`requests ${asked.id}`, `ends ${done.id}`]);
  });

  it.each<[NotificationSettings['sound'], boolean, boolean]>([
    ['needs', false, true],
    ['all', false, false],
    ['off', true, true],
  ])('sound %s: a request is silent %s, an end is silent %s', (sound, request, end) => {
    const h = harness();
    h.fake.settings = { needs: true, finished: true, tells: 'words', sound };
    h.request({ subject: 'a' });
    h.end({ subject: 'b' });
    expect(h.fake.shown.map((shown) => shown.notice.silent)).toEqual([request, end]);
  });

  it('only a request stays on the screen', () => {
    const h = harness();
    h.request({ subject: 'a' });
    h.end({ subject: 'b' });
    expect(h.fake.shown.map((shown) => shown.notice.sticky)).toEqual([true, false]);
  });
});

it('a request or an end that the system did not show does not come again', () => {
  const h = harness();
  h.request({ subject: 'a' });
  h.end({ subject: 'b' });
  for (const { notice } of h.fake.shown) notice.onFailed();
  h.focus(true);
  h.focus(false);
  expect(h.fake.shown).toHaveLength(2);
});

describe('a click', () => {
  it.each<[Partial<Notice>, OpenTarget]>([
    [{ mode: 'chat' }, { kind: 'conversation', id: CONV, mode: 'chat' }],
    [{ subject: 'images', mode: null }, { kind: 'images' }],
    [{ subject: 'download:7', mode: null }, { kind: 'models' }],
    [{ subject: 'personal', mode: null }, { kind: 'personal' }],
    [{ subject: 'tell:held', mode: null }, { kind: 'personal' }],
    [
      { subject: 'tell:m1', mode: null },
      { kind: 'personal', message: 'm1' },
    ],
  ])('on %o opens its subject and takes the notification away', (fields, target) => {
    const h = harness();
    h.request(fields);
    h.fake.shown[0].notice.onClick();
    expect(h.fake.opened).toEqual([target]);
    expect(h.up()).toEqual([]);
  });

  it('only brings the window up while it shows another computer', () => {
    const h = harness();
    h.request();
    h.fake.ownApp = false;
    h.fake.shown[0].notice.onClick();
    expect(h.fake.opened).toEqual([]);
    expect(h.fake.windows).toBe(1);
  });

  it('works after the next notice took the place', () => {
    const h = harness();
    h.request();
    const second = h.request();
    h.fake.shown[0].notice.onClick();
    expect(h.fake.opened).toHaveLength(1);
    expect(h.up()).toEqual([second.id]);
  });
});

it('reports a failure of the system or of the sender, and goes on', () => {
  const broken = (): never => {
    throw new Error('broken');
  };
  const h = harness({
    notify: broken,
    push: { targets: () => [PHONE], send: broken, withdraw: broken },
  });
  h.leave();
  const asked = h.request();
  h.withdraw(asked);
  expect(h.fake.errors).toHaveLength(3);
  const focus = harness({ windowFocused: broken });
  focus.request();
  focus.router.windowChanged();
  expect(focus.fake.errors).toHaveLength(2);
});

it('keeps the subjects equal to the dashboard', () => {
  expect(IMAGES_SUBJECT).toBe(dashboard.IMAGES_SUBJECT);
  expect(PERSONAL_SUBJECT).toBe(dashboard.PERSONAL_SUBJECT);
  expect(TELL_PREFIX).toBe(dashboard.TELL_PREFIX);
  expect(TELLS_HELD_SUBJECT).toBe(dashboard.TELLS_HELD_SUBJECT);
});

describe('a message of Personal', () => {
  const REPORT: Partial<Notice> = { needsPerson: false, title: 'Router prices', fixed: 'Something for you' };
  const last = (h: ReturnType<typeof harness>): SystemNotice => {
    const shown = h.fake.shown.at(-1);
    if (shown === undefined) throw new Error('nothing was shown');
    return shown.notice;
  };
  const press = (h: ReturnType<typeof harness>, label: string): void => {
    const button = last(h).buttons.find((candidate) => candidate.label === label);
    if (button === undefined) throw new Error(`no button ${label}`);
    button.onPress();
  };

  it('is told with the switches for work off, and not with its own off', () => {
    const h = harness();
    h.fake.settings = { needs: false, finished: false, tells: 'words', sound: 'needs' };
    const reminder = h.tell();
    const report = h.tell({ ...REPORT, subject: 'tell:m2' });
    expect(h.up()).toEqual([reminder.id, report.id]);
    h.fake.settings = { needs: true, finished: true, tells: 'off', sound: 'needs' };
    h.tell({ subject: 'tell:m3' });
    h.tell({ ...REPORT, subject: 'tell:held' });
    expect(h.fake.shown).toHaveLength(2);
  });

  it('keeps the words and the name of a job off this screen when the setting says so', () => {
    const h = harness();
    h.fake.settings = { ...h.fake.settings, tells: 'fixed' };
    h.tell();
    expect(last(h)).toMatchObject({ title: 'Personal', body: 'A reminder is due' });
    expect(JSON.stringify(last(h))).not.toContain('dentist');
    h.fake.settings = { ...h.fake.settings, tells: 'words' };
    h.tell({ subject: 'tell:m2' });
    expect(last(h)).toMatchObject({ title: 'Reminder', body: 'Call the dentist' });
  });

  it('makes a sound and stays on the screen only when it needs the person', () => {
    const h = harness();
    h.tell();
    h.tell({ ...REPORT, subject: 'tell:m2' });
    expect(h.fake.shown.map(({ notice: { silent, sticky } }) => [silent, sticky])).toEqual([
      [false, true],
      [true, false],
    ]);
  });

  it('has Done and Later, and the messages of a night have no button', () => {
    const h = harness();
    h.tell();
    expect(last(h).buttons.map(({ label }) => label)).toEqual(['Done', 'Later']);
    h.tell({ ...REPORT, subject: 'tell:held' });
    expect(last(h).buttons).toEqual([]);
    h.request();
    expect(last(h).buttons).toEqual([]);
  });

  it('hands a press on, and counts a second one no more once the message is over', async () => {
    const h = harness();
    const told = h.tell();
    press(h, 'Later');
    expect(h.fake.answers).toEqual(['later m1']);
    expect(h.up()).toEqual([]);
    await Promise.resolve();
    h.withdraw(told);
    press(h, 'Done');
    expect(h.fake.answers).toHaveLength(1);
  });

  it.each<[string, () => Promise<boolean>]>([
    ['nobody took', () => Promise.resolve(false)],
    ['failed', () => Promise.reject(new Error('gone'))],
  ])('comes back after a press that %s', async (_name, takes) => {
    const h = harness();
    const told = h.tell();
    h.fake.takes = takes;
    press(h, 'Done');
    expect(h.up()).toEqual([]);
    await vi.waitFor(() => expect(h.up()).toEqual([told.id]));
    expect(h.fake.shown).toHaveLength(2);
  });

  it('does not come back when it ended, or the person came to its page, while a press waited', async () => {
    const h = harness();
    const told = h.tell();
    h.fake.takes = () => {
      h.withdraw(told);
      return Promise.resolve(false);
    };
    press(h, 'Done');
    await new Promise(setImmediate);
    expect(h.fake.shown).toHaveLength(1);

    h.tell({ subject: 'tell:m2' });
    h.fake.takes = () => {
      h.fake.page = '/personal';
      h.focus(true);
      return Promise.resolve(false);
    };
    press(h, 'Done');
    await new Promise(setImmediate);
    expect(h.fake.shown).toHaveLength(2);
  });

  it.each<[string, (h: ReturnType<typeof harness>) => void]>([
    [
      'the window goes to another page',
      (h) => {
        h.fake.page = '/personal/memory';
        h.router.windowChanged();
      },
    ],
    ['the window loses the focus', (h) => h.focus(false)],
    ['the screen locks', (h) => h.router.locked()],
    ['nobody touches the computer any more', (h) => h.advance(AWAY_IDLE_MS + POLL_MS, 'idle')],
  ])('waits while its page is in front, and comes once %s, if no card was seen', (_name, go) => {
    const h = harness({ push: undefined });
    h.fake.page = '/personal';
    h.focus(true);
    const seen = h.tell();
    const reminder = h.tell({ subject: 'tell:m2' });
    const report = h.tell({ ...REPORT, subject: 'tell:m3' });
    h.withdraw(seen);
    h.advance(PHONE_AFTER_MS);
    expect(h.fake.shown).toEqual([]);
    go(h);
    expect(h.up()).toEqual([reminder.id, report.id]);
    expect(h.fake.timers).toHaveLength(h.fake.page === '/personal' && h.fake.focused ? 1 : 0);
    h.focus(true);
    h.focus(false);
    expect(h.fake.shown).toHaveLength(2);
  });

  it('leaves the end of a turn in the thread to the person who had it in front', () => {
    const h = harness();
    h.fake.page = '/personal';
    h.focus(true);
    h.end({ subject: 'personal', mode: null, title: 'Personal' });
    h.focus(false);
    expect(h.fake.shown).toEqual([]);
  });

  it('that the system did not show comes again when the person is at the window or unlocks, and never by itself', () => {
    const h = harness();
    h.fake.phones = [];
    const told = h.tell();
    last(h).onFailed();
    h.advance(PHONE_AFTER_MS);
    h.viewers({ local: [CONV] });
    h.router.locked();
    expect(h.fake.shown).toHaveLength(1);
    h.router.unlocked();
    expect(h.fake.shown).toHaveLength(2);
    last(h).onFailed();
    h.focus(true);
    expect(h.fake.shown).toHaveLength(3);
    h.focus(false);
    expect(h.fake.shown).toHaveLength(3);
    expect(last(h).id).toBe(told.id);
  });

  it('that the system refuses is not asked again by the poll while the person is away from its page', () => {
    const h = harness({ push: undefined });
    h.fake.page = '/personal';
    h.focus(true);
    h.tell();
    h.advance(AWAY_IDLE_MS + POLL_MS, 'idle');
    expect(h.fake.shown).toHaveLength(1);
    last(h).onFailed();
    h.advance(POLL_MS * 10, 'idle');
    expect(h.fake.shown).toHaveLength(1);
  });

  it('goes at once to every phone while one has Personal open, since only that phone knows what its page shows', () => {
    const h = harness();
    h.fake.phones = [PHONE, { ...PHONE, deviceId: 'pocket' }, { ...PHONE, deviceId: 'quiet', tells: 'off' }];
    h.viewers({ peer: ['personal'] });
    const reminder = h.tell();
    const report = h.tell({ ...REPORT, subject: 'tell:m2' });
    const both = [reminder, report].flatMap(({ id }) => [`phone ${id}`, `pocket ${id}`]);
    expect(h.fake.sent).toEqual(both);
    expect(h.fake.shown).toEqual([]);
    h.viewers({});
    expect(h.fake.sent).toEqual(both);
    expect(h.up()).toEqual([reminder.id, report.id]);
  });

  it('still waits for the desk when a phone opens Personal later, and goes when its time comes', () => {
    const h = harness();
    const told = h.tell();
    h.viewers({ peer: ['personal'] });
    expect(h.up()).toEqual([]);
    expect(h.fake.sent).toEqual([]);
    h.advance(PHONE_AFTER_MS);
    expect(h.fake.sent).toEqual([`phone ${told.id}`]);
  });

  it('goes only to the phones that asked for it, whatever their other switches say', () => {
    const h = harness();
    h.fake.phones = [
      { deviceId: 'old', needsPerson: true, finished: true, tells: 'off' },
      { deviceId: 'words', needsPerson: false, finished: false, tells: 'words' },
      { deviceId: 'fixed', needsPerson: false, finished: false, tells: 'fixed' },
    ];
    h.leave();
    const reminder = h.tell();
    const report = h.tell({ ...REPORT, subject: 'tell:m2' });
    expect(h.fake.sent).toEqual([
      `words ${reminder.id}`,
      `fixed ${reminder.id}`,
      `words ${report.id}`,
      `fixed ${report.id}`,
    ]);
  });

  it('is taken back from this screen and from each phone that got it, a report too', () => {
    const h = harness();
    h.leave();
    const report = h.tell(REPORT);
    expect(h.fake.sent).toEqual([`phone ${report.id}`]);
    h.withdraw(report);
    expect(h.up()).toEqual([]);
    expect(h.fake.withdrawn).toEqual([`phone ${report.id}`]);
  });

  it('is taken back from a phone after the person looked at it here first', () => {
    const h = harness();
    h.leave();
    const report = h.tell(REPORT);
    h.fake.touched = h.fake.now;
    h.router.unlocked();
    h.fake.page = '/personal';
    h.focus(true);
    expect(h.fake.withdrawn).toEqual([]);
    h.withdraw(report);
    expect(h.fake.withdrawn).toEqual([`phone ${report.id}`]);
  });

  it('outlives the Control Panel that told it, and ends when the next one says that it is over', () => {
    const h = harness();
    h.leave();
    const told = h.tell();
    const asked = h.request();
    h.router.childGone();
    expect(h.up()).toEqual([told.id]);
    expect(h.fake.withdrawn).toEqual([`phone ${asked.id}`]);
    h.withdraw({ ...told, id: 'of-another-process' });
    expect(h.up()).toEqual([]);
    expect(h.fake.withdrawn).toEqual([`phone ${asked.id}`, `phone ${told.id}`]);
  });

  it('stays on the phones when the app quits, and leaves this screen, where nobody hears a click', () => {
    const h = harness();
    h.leave();
    h.tell();
    h.router.dispose();
    expect(h.up()).toEqual([]);
    expect(h.fake.withdrawn).toEqual([]);
    press(h, 'Done');
    expect(h.fake.answers).toEqual([]);
  });
});

describe('a turn of the thread of Personal', () => {
  it('goes to a phone with the messages off, and not to an app that does not know Personal', () => {
    const h = harness();
    const { tells: _none, ...old } = PHONE;
    h.fake.phones = [
      { ...PHONE, deviceId: 'off', tells: 'off' },
      { ...old, deviceId: 'old' },
    ];
    h.leave();
    h.tell();
    const done = h.end({ subject: 'personal', mode: null, title: 'Personal' });
    const work = h.end();
    expect(h.fake.sent).toEqual([`off ${done.id}`, `off ${work.id}`, `old ${work.id}`]);
  });

  it('is told nowhere while a phone has the thread open', () => {
    const h = harness();
    h.viewers({ peer: ['personal'] });
    h.leave();
    h.end({ subject: 'personal', mode: null, title: 'Personal' });
    expect([h.fake.sent, h.fake.shown]).toEqual([[], []]);
  });

  it('is told like the end of any work, and not on its open page', () => {
    const h = harness();
    const done = h.end({ subject: 'personal', mode: null, title: 'Personal' });
    expect(h.up()).toEqual([done.id]);
    expect(h.fake.shown[0].notice.buttons).toEqual([]);
    h.fake.page = '/personal';
    h.focus(true);
    expect(h.up()).toEqual([]);
    h.end({ subject: 'personal', mode: null, title: 'Personal' });
    expect(h.fake.shown).toHaveLength(1);
  });
});
