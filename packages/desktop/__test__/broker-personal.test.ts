/** Personal in MAIN's Control Panel broker: a start with no window, the state of the computer, and presses. */

import type { PersonalCommand, PersonalControl, Presence } from '@mlx-node/dashboard';
import { describe, expect, it } from 'vite-plus/test';

import { PERSONAL_MESSAGE } from '../src/control-panel/personal-messages.js';
import {
  createControlPanelBroker,
  type BrokerDeps,
  type BrokerEvent,
  type BrokerPort,
  type ControlPanelChild,
} from '../src/main/broker.js';

interface Spawn {
  heard: unknown[];
  /** The next posts throw, as when the channel is gone. */
  closed: boolean;
  exit(code: number | null): void;
  say(message: unknown): void;
}

function harness() {
  const spawns: Spawn[] = [];
  const events: BrokerEvent[] = [];
  const controls: PersonalControl[] = [];
  const timers: Array<{ fn: () => void; cancelled: boolean }> = [];
  const fake = { gone: 0, channels: 0, idle: 1 };
  const port = (): BrokerPort => ({ close(): void {} });
  const deps: BrokerDeps<object> = {
    spawn(handlers): ControlPanelChild {
      const record: Spawn = {
        heard: [],
        closed: false,
        exit: (code) => handlers.onExit(code),
        say: (message) => handlers.onMessage(message),
      };
      spawns.push(record);
      const hear = (value: unknown): void => {
        if (record.closed) throw new Error('channel closed');
        record.heard.push(value);
      };
      return {
        sendPort(): void {},
        kill(): void {},
        forceKill(): void {},
        ping(): void {},
        sendAppUpdate(): void {},
        sendPresence: hear,
        sendPersonalCommand: hear,
        pid: () => 1,
      };
    },
    createChannel: () => {
      fake.channels += 1;
      return { port1: port(), port2: port() };
    },
    sendToRenderer(): void {},
    isRendererAlive: () => true,
    report: (event) => events.push(event),
    engine(): void {},
    appUpdate(): void {},
    personal: (control) => controls.push(control),
    personalGone: () => {
      fake.gone += 1;
    },
    presence: () => presence(fake.idle),
    record: () => null,
    now: () => 1_000,
    delay(fn): () => void {
      const timer = { fn, cancelled: false };
      timers.push(timer);
      return () => {
        timer.cancelled = true;
      };
    },
  };
  return {
    broker: createControlPanelBroker(deps, { restart: { backoffBaseMs: 10 } }),
    spawns,
    events,
    controls,
    fake,
    /** Runs every timer set so far: the ping, and the restart after an exit. */
    fire(): void {
      for (const timer of timers.splice(0)) if (!timer.cancelled) timer.fn();
    },
  };
}

const presence = (idleSeconds: number): Presence => ({ asleep: false, onBattery: false, locked: false, idleSeconds });
const RESUME: PersonalCommand = { action: 'resume' };
const control = (value: unknown) => ({ type: PERSONAL_MESSAGE, control: value });

describe('a start with no window', () => {
  it('runs one Control Panel, serves a window later from the same one, and restarts it by itself', () => {
    const h = harness();
    h.broker.start();
    h.broker.start();
    expect(h.spawns).toHaveLength(1);
    expect(h.fake.channels).toBe(0);
    h.spawns[0]!.exit(1);
    expect(h.fake.gone).toBe(1);
    h.fire();
    expect(h.spawns).toHaveLength(2);
    h.broker.attach({});
    expect(h.spawns).toHaveLength(2);
    expect(h.fake.channels).toBe(1);
  });

  it('does nothing after the app began to quit', async () => {
    const h = harness();
    await h.broker.dispose();
    h.broker.start();
    expect(h.spawns).toEqual([]);
  });
});

describe('the state of the computer', () => {
  it('goes to each new Control Panel as it is then, and on every change to the one that lives', () => {
    const h = harness();
    h.broker.sendPresence(presence(3));
    h.broker.start();
    h.broker.sendPresence(presence(4));
    h.fake.idle = 90;
    h.spawns[0]!.exit(1);
    h.fire();
    expect(h.spawns.map(({ heard }) => heard)).toEqual([[presence(1), presence(4)], [presence(90)]]);
    h.spawns[1]!.closed = true;
    expect(() => h.broker.sendPresence(presence(5))).not.toThrow();
  });
});

describe('a press', () => {
  it('is taken by a Control Panel that lives, and by none that is gone or on its way out', () => {
    const h = harness();
    expect(h.broker.sendPersonalCommand(RESUME)).toBe(false);
    h.broker.start();
    expect(h.broker.sendPersonalCommand(RESUME)).toBe(true);
    expect(h.spawns[0]!.heard.at(-1)).toEqual(RESUME);
    h.spawns[0]!.closed = true;
    expect(h.broker.sendPersonalCommand(RESUME)).toBe(false);
    h.spawns[0]!.closed = false;
    void h.broker.dispose();
    expect(h.broker.sendPersonalCommand(RESUME)).toBe(false);
  });
});

describe('what Personal says', () => {
  it('reaches MAIN only in its exact shape', () => {
    const h = harness();
    h.broker.start();
    const awake: PersonalControl = { action: 'awake', on: true };
    h.spawns[0]!.say(control(awake));
    h.spawns[0]!.say(control({ ...awake, path: '/etc' }));
    expect(h.controls).toEqual([awake]);
    expect(h.events.filter(({ type }) => type === 'personal-message-ignored')).toHaveLength(1);
  });

  it('is dropped from a Control Panel that is gone', () => {
    const h = harness();
    h.broker.start();
    h.spawns[0]!.exit(1);
    h.spawns[0]!.say(control({ action: 'awake', on: true }));
    expect(h.controls).toEqual([]);
  });
});
