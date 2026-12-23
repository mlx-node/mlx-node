/**
 * What MAIN does for Personal without Electron: the state for the menu bar, the way of a press to a Control Panel that
 * may have to start first, the state of the computer, the block on sleep and the login item.
 */

import type { PersonalCommand, PersonalControl, Presence } from '@mlx-node/dashboard';
import type { LoginItemSettings } from 'electron';
import { describe, expect, it } from 'vite-plus/test';

import { createKeepAwake } from '../src/main/keep-awake.js';
import { argsAfterRestart, AT_LOGIN_ARG, createLoginItem } from '../src/main/login-item.js';
import { createPersonalMain, PANEL_WAIT_MS } from '../src/main/personal.js';
import { createPowerWatch, PRESENCE_BEAT_MS } from '../src/main/power.js';

/** Timers that a test runs by hand. */
function clock() {
  let now = 0;
  let timers: Array<{ at: number; fn: () => void }> = [];
  return {
    waiting: () => timers.length,
    delay: (fn: () => void, ms: number) => {
      const timer = { at: now + ms, fn };
      timers.push(timer);
      return () => {
        timers = timers.filter((other) => other !== timer);
      };
    },
    advance: (ms: number) => {
      const until = now + ms;
      for (;;) {
        const next = timers.filter((timer) => timer.at <= until).sort((a, b) => a.at - b.at)[0];
        if (next === undefined) break;
        timers = timers.filter((timer) => timer !== next);
        now = next.at;
        next.fn();
      }
      now = until;
    },
  };
}

const state = (fields: Partial<Extract<PersonalControl, { action: 'state' }>> = {}): PersonalControl => ({
  action: 'state',
  on: true,
  paused: false,
  until: null,
  running: null,
  needs: 0,
  ...fields,
});

describe('createPersonalMain', () => {
  function harness(on = true) {
    const time = clock();
    const fake = {
      on,
      kept: [] as boolean[],
      asks: 0,
      starts: 0,
      sent: [] as PersonalCommand[],
      /** Whether a Control Panel takes what is sent. */
      takes: true,
      awake: [] as boolean[],
      changes: 0,
    };
    const main = createPersonalMain({
      isOn: () => fake.on,
      keepOn: (next) => {
        fake.on = next;
        fake.kept.push(next);
      },
      askToNotify: () => {
        fake.asks += 1;
      },
      start: () => {
        fake.starts += 1;
      },
      send: (command) => {
        if (fake.takes) fake.sent.push(command);
        return fake.takes;
      },
      keepAwake: (next) => fake.awake.push(next),
      changed: () => {
        fake.changes += 1;
      },
      delay: time.delay,
    });
    return { fake, time, main };
  }

  it('says nothing while Personal is off, and that it starts before the Control Panel spoke', () => {
    expect(harness(false).main.view()).toBeNull();
    const h = harness();
    expect(h.main.view()).toEqual({ phase: 'starting' });
    h.main.control(state({ needs: 2 }));
    expect(h.main.view()).toEqual({ phase: 'on', paused: false, until: null, running: null, needs: 2 });
    h.main.panelGone();
    expect(h.main.view()).toEqual({ phase: 'starting' });
    h.main.panelGaveUp();
    expect(h.main.view()).toEqual({ phase: 'stopped' });
    expect(h.fake.changes).toBe(3);
  });

  it('keeps whether Personal is on for the next start of the app, and only when it changed', () => {
    const h = harness(false);
    h.main.control(state({ on: false }));
    h.main.control(state());
    h.main.control(state({ needs: 1 }));
    expect(h.fake.kept).toEqual([true]);
    h.main.panelGone();
    expect(h.fake.on).toBe(true);
    h.main.control(state({ on: false }));
    expect(h.fake.kept).toEqual([true, false]);
    expect(h.main.view()).toBeNull();
  });

  it('has the system ask for the notifications when the person turns Personal on, not at each state and not at Off', () => {
    const h = harness(false);
    h.main.control(state({ on: false }));
    expect(h.fake.asks).toBe(0);
    h.main.control(state());
    h.main.control(state({ needs: 1 }));
    expect(h.fake.asks).toBe(1);
    h.main.control(state({ on: false }));
    expect(h.fake.asks).toBe(1);
  });

  it('lets the computer sleep once the Control Panel of the run is gone', () => {
    const h = harness();
    h.main.control({ action: 'awake', on: true });
    h.main.panelGone();
    expect(h.fake.awake).toEqual([true, false]);
  });

  it('hands a press over at once to a Control Panel that told its state', async () => {
    const h = harness();
    h.main.control(state());
    expect(await h.main.answer('m1', 'done')).toBe(true);
    expect(h.fake.sent).toEqual([{ action: 'answer', messageId: 'm1', answer: 'done' }]);
    expect(h.fake.starts).toBe(0);
    h.fake.takes = false;
    expect(await h.main.answer('m1', 'done')).toBe(false);
  });

  it('starts the Control Panel for a press, and waits over a crash until it told its state', async () => {
    const h = harness();
    const first = h.main.answer('m1', 'done');
    const second = h.main.answer('m2', 'later');
    expect(h.fake.starts).toBeGreaterThan(0);
    h.main.panelGone();
    h.time.advance(PANEL_WAIT_MS - 1);
    expect(h.fake.sent).toEqual([]);
    h.main.control(state());
    expect(await Promise.all([first, second])).toEqual([true, true]);
    expect(h.fake.sent.map((command) => command.action === 'answer' && command.messageId)).toEqual(['m1', 'm2']);
    expect(h.time.waiting()).toBe(0);
  });

  it.each<[string, (h: ReturnType<typeof harness>) => void]>([
    ['after a minute', (h) => h.time.advance(PANEL_WAIT_MS)],
    ['once no Control Panel starts any more', (h) => h.main.panelGaveUp()],
    ['when the app quits', (h) => h.main.dispose()],
  ])('gives a press up %s, and sends nothing later', async (_name, over) => {
    const h = harness();
    const pressed = h.main.answer('m1', 'done');
    over(h);
    expect(await pressed).toBe(false);
    h.main.control(state());
    expect(h.fake.sent).toEqual([]);
    expect(h.time.waiting()).toBe(0);
  });
});

describe('createPowerWatch', () => {
  function harness() {
    const time = clock();
    const fake = {
      idle: () => 5,
      battery: () => false,
      listens: true,
      sent: [] as Presence[],
    };
    const watch = createPowerWatch({
      idleSeconds: () => fake.idle(),
      onBattery: () => fake.battery(),
      listens: () => fake.listens,
      send: (presence) => fake.sent.push(presence),
      delay: time.delay,
    });
    return { fake, time, watch };
  }

  it('tells each change at once', () => {
    const { fake, watch } = harness();
    watch.slept();
    watch.woke();
    watch.locked();
    watch.unlocked();
    fake.battery = () => true;
    watch.batteryChanged();
    expect(fake.sent.map(({ asleep, locked, onBattery }) => [asleep, locked, onBattery])).toEqual([
      [true, false, false],
      [false, false, false],
      [false, true, false],
      [false, false, false],
      [false, false, true],
    ]);
  });

  it('counts an unlocked computer as awake when the event of its wake got lost', () => {
    const { watch } = harness();
    watch.slept();
    watch.locked();
    watch.unlocked();
    expect(watch.now()).toMatchObject({ asleep: false, locked: false });
  });

  it('tells the idle time on a slow beat, and only while a Control Panel hears it', () => {
    const { fake, time, watch } = harness();
    fake.idle = () => 700;
    time.advance(PRESENCE_BEAT_MS);
    expect(fake.sent).toEqual([{ asleep: false, onBattery: false, locked: false, idleSeconds: 700 }]);
    fake.listens = false;
    time.advance(PRESENCE_BEAT_MS * 3);
    watch.locked();
    expect(fake.sent).toHaveLength(1);
    fake.listens = true;
    time.advance(PRESENCE_BEAT_MS);
    expect(fake.sent.at(-1)).toMatchObject({ locked: true });
    watch.dispose();
    time.advance(PRESENCE_BEAT_MS * 3);
    expect(fake.sent).toHaveLength(2);
  });

  it('counts a computer in use on mains when the system answers nothing', () => {
    const { fake, watch } = harness();
    fake.idle = () => {
      throw new Error('no session');
    };
    fake.battery = () => {
      throw new Error('no battery');
    };
    expect(watch.now()).toEqual({ asleep: false, onBattery: false, locked: false, idleSeconds: 0 });
  });
});

describe('createKeepAwake', () => {
  it('holds one block for as long as any reason holds', () => {
    const calls: string[] = [];
    let next = 0;
    const awake = createKeepAwake({
      start: () => {
        next += 1;
        calls.push(`start ${next}`);
        return next;
      },
      stop: (id) => calls.push(`stop ${id}`),
    });
    awake.set('sharing', true);
    awake.set('personal', true);
    awake.set('personal', true);
    awake.set('sharing', false);
    expect(calls).toEqual(['start 1']);
    awake.set('personal', false);
    awake.set('personal', false);
    expect(calls).toEqual(['start 1', 'stop 1']);
    awake.set('sharing', true);
    awake.dispose();
    expect(calls).toEqual(['start 1', 'stop 1', 'start 2', 'stop 2']);
  });
});

describe('createLoginItem', () => {
  const OFF: LoginItemSettings = {
    openAtLogin: false,
    wasOpenedAtLogin: false,
    status: 'not-registered',
    executableWillLaunchAtLogin: false,
    launchItems: [],
  };

  function harness(platform: NodeJS.Platform, system: Partial<LoginItemSettings> = {}, installed = true, argv = ['x']) {
    const calls: unknown[] = [];
    const item = createLoginItem({
      platform,
      installed,
      argv,
      app: {
        getLoginItemSettings: (options) => {
          calls.push(['get', options]);
          return { ...OFF, ...system };
        },
        setLoginItemSettings: (settings) => calls.push(['set', settings]),
      },
    });
    return { item, calls };
  }

  it('does not exist on Linux, in the store and in a build that is not installed', () => {
    for (const h of [harness('linux'), harness('win32', {}, false), harness('darwin', {}, false)]) {
      expect(h.item.state()).toBeNull();
      h.item.set(true);
      expect(h.item.startedThisProcess()).toBe(false);
      expect(h.calls).toEqual([]);
    }
  });

  it('is on in macOS also while the person still has to allow it', () => {
    expect(harness('darwin').item.state()).toEqual({ on: false, needsApproval: false });
    expect(harness('darwin', { openAtLogin: true, status: 'enabled' }).item.state()).toEqual({
      on: true,
      needsApproval: false,
    });
    expect(harness('darwin', { status: 'requires-approval' }).item.state()).toEqual({ on: true, needsApproval: true });
  });

  it('is off in Windows when the Task Manager turned the entry off', () => {
    expect(harness('win32', { openAtLogin: true, executableWillLaunchAtLogin: true }).item.state()?.on).toBe(true);
    expect(harness('win32', { openAtLogin: true, executableWillLaunchAtLogin: false }).item.state()?.on).toBe(false);
  });

  it('asks Windows about exactly the entry it makes', () => {
    const { item, calls } = harness('win32');
    item.set(true);
    item.state();
    expect(calls).toEqual([
      ['set', { openAtLogin: true, args: [AT_LOGIN_ARG] }],
      ['get', { args: [AT_LOGIN_ARG] }],
    ]);
  });

  it('knows a start at login, and a restart that a person asked for is none', () => {
    expect(harness('darwin', { wasOpenedAtLogin: true }).item.startedThisProcess()).toBe(true);
    expect(harness('darwin').item.startedThisProcess()).toBe(false);
    const argv = ['Portato.exe', AT_LOGIN_ARG, '--trace'];
    expect(harness('win32', {}, true, argv).item.startedThisProcess()).toBe(true);
    expect(argsAfterRestart(argv)).toEqual(['--trace']);
  });
});
