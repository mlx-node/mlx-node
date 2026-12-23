/** Personal's messages between MAIN and the Control Panel, and what waits until Personal listens. */

import type { PersonalCommand, PersonalControl, Presence } from '@mlx-node/dashboard';
import { describe, expect, it } from 'vite-plus/test';

import {
  createPersonalPort,
  PERSONAL_COMMAND_MESSAGE,
  PERSONAL_MESSAGE,
  POWER_MESSAGE,
  readPersonalCommandMessage,
  readPersonalMessage,
  readPowerMessage,
} from '../src/control-panel/personal-messages.js';

const STATE: PersonalControl = {
  action: 'state',
  on: true,
  paused: true,
  until: 1_797_480_000_000,
  running: 'GPU prices',
  needs: 2,
};
const PRESENCE: Presence = { asleep: false, onBattery: true, locked: false, idleSeconds: 12 };

const control = (value: unknown) => ({ type: PERSONAL_MESSAGE, control: value });
const command = (value: unknown) => ({ type: PERSONAL_COMMAND_MESSAGE, command: value });
const power = (value: unknown) => ({ type: POWER_MESSAGE, presence: value });

describe('the readers', () => {
  it('take each message of their own type, and leave every other one to the next reader', () => {
    for (const value of [
      STATE,
      { ...STATE, until: null, running: null, needs: 0 },
      { action: 'awake', on: false },
    ] satisfies PersonalControl[]) {
      expect(readPersonalMessage(control(value))).toEqual(value);
    }
    for (const value of [
      { action: 'pause', until: null },
      { action: 'pause', until: 'hour' },
      { action: 'pause', until: 'tomorrow' },
      { action: 'pause', until: 1_797_480_000_000 },
      { action: 'resume' },
      { action: 'answer', messageId: 'm1', answer: 'later' },
    ] satisfies PersonalCommand[]) {
      expect(readPersonalCommandMessage(command(value))).toEqual(value);
    }
    expect(readPowerMessage(power(PRESENCE))).toEqual(PRESENCE);
    for (const read of [readPersonalMessage, readPersonalCommandMessage, readPowerMessage]) {
      for (const other of [null, 'mlx-personal', [], {}, { type: 'mlx-notice', event: {} }]) {
        expect(read(other)).toBeNull();
      }
    }
  });

  it('refuse a message with a key too many, a key too few or a value of another kind', () => {
    for (const bad of [
      { type: PERSONAL_MESSAGE },
      { ...control(STATE), extra: 1 },
      control({ ...STATE, title: 'x' }),
      control({ ...STATE, on: 'yes' }),
      control({ ...STATE, until: Number.NaN }),
      control({ ...STATE, running: 'x'.repeat(61) }),
      control({ ...STATE, running: '' }),
      control({ ...STATE, needs: 1.5 }),
      control({ ...STATE, needs: -1 }),
      control({ action: 'awake' }),
      control({ action: 'quit', on: true }),
    ]) {
      expect(readPersonalMessage(bad), JSON.stringify(bad)).toBe('invalid');
    }
    for (const bad of [
      command({ action: 'pause' }),
      command({ action: 'pause', until: 'forever' }),
      command({ action: 'resume', now: true }),
      command({ action: 'answer', messageId: '', answer: 'done' }),
      command({ action: 'answer', messageId: 'm1', answer: 'delete' }),
      command({ action: 'answer', messageId: 'm'.repeat(201), answer: 'done' }),
    ]) {
      expect(readPersonalCommandMessage(bad), JSON.stringify(bad)).toBe('invalid');
    }
    for (const bad of [
      power({ ...PRESENCE, idleSeconds: -1 }),
      power({ ...PRESENCE, locked: null }),
      power({ asleep: false }),
    ]) {
      expect(readPowerMessage(bad), JSON.stringify(bad)).toBe('invalid');
    }
  });
});

describe('the port of the Control Panel', () => {
  it('hands over what MAIN said before Personal listened: each press, and the last state of the computer', () => {
    const { port, ...main } = createPersonalPort(() => undefined);
    main.presence({ ...PRESENCE, asleep: true });
    main.presence(PRESENCE);
    main.command({ action: 'answer', messageId: 'm1', answer: 'done' });
    main.command({ action: 'resume' });
    const heard: unknown[] = [];
    port.onCommand((value) => heard.push(value));
    port.onPresence((value) => heard.push(value));
    main.command({ action: 'pause', until: null });
    expect(heard).toEqual([
      { action: 'answer', messageId: 'm1', answer: 'done' },
      { action: 'resume' },
      PRESENCE,
      { action: 'pause', until: null },
    ]);
  });

  it('cuts the title of a run between two characters, so that MAIN takes the message', () => {
    const posted: unknown[] = [];
    const { port } = createPersonalPort((message) => posted.push(message));
    for (const running of ['🍰'.repeat(40), 'x'.repeat(60), '']) port.control({ ...STATE, running });
    const read = posted.map((message) => readPersonalMessage(message));
    expect(read).toEqual([
      { ...STATE, running: `${'🍰'.repeat(29)}…` },
      { ...STATE, running: 'x'.repeat(60) },
      { ...STATE, running: null },
    ]);
  });
});
