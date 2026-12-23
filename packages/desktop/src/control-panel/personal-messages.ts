/**
 * Personal's messages on the Control Panel's parent port, each one way: `{type: 'mlx-personal', control}` tells MAIN its
 * state, `{type: 'mlx-personal-command', command}` is a press in the menu bar or on a notification, and
 * `{type: 'mlx-power', presence}` is what only MAIN knows of the computer. Each reader takes exactly its keys and copies
 * each field. Electron-free and free of dashboard values: MAIN's broker imports it too.
 */

import type { PersonalCommand, PersonalControl, PersonalMainPort, Presence } from '@mlx-node/dashboard';

export const PERSONAL_MESSAGE = 'mlx-personal';
export const PERSONAL_COMMAND_MESSAGE = 'mlx-personal-command';
export const POWER_MESSAGE = 'mlx-power';

/** The longest title of a run, in UTF-16 units. */
const RUNNING_MAX = 60;
const ID_MAX = 200;
/** Only a Control Panel that never makes its runtime fills it. */
const EARLY_COMMANDS_MAX = 32;

type Fields = Record<string, unknown>;

function exact(value: unknown, keys: readonly string[]): Fields | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const own = Object.keys(value);
  if (own.length !== keys.length || !keys.every((key) => Object.hasOwn(value, key))) return null;
  return value as Fields;
}

function isTime(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function isText(value: unknown, max: number): value is string {
  return typeof value === 'string' && value.length >= 1 && value.length <= max;
}

/** The field `key` of an envelope of `type`: null for another type, `invalid` unless `read` takes it. */
function readEnvelope<T>(
  value: unknown,
  type: string,
  key: string,
  read: (field: unknown) => T | null,
): T | 'invalid' | null {
  if (typeof value !== 'object' || value === null || (value as Fields).type !== type) return null;
  const envelope = exact(value, ['type', key]);
  return envelope === null ? 'invalid' : (read(envelope[key]) ?? 'invalid');
}

function readControl(value: unknown): PersonalControl | null {
  const awake = exact(value, ['action', 'on']);
  if (awake?.action === 'awake') return typeof awake.on === 'boolean' ? { action: 'awake', on: awake.on } : null;
  const v = exact(value, ['action', 'on', 'paused', 'until', 'running', 'needs']);
  if (v?.action !== 'state' || typeof v.on !== 'boolean' || typeof v.paused !== 'boolean') return null;
  if (v.until !== null && !isTime(v.until)) return null;
  if (v.running !== null && !isText(v.running, RUNNING_MAX)) return null;
  if (!isTime(v.needs) || !Number.isInteger(v.needs)) return null;
  return { action: 'state', on: v.on, paused: v.paused, until: v.until, running: v.running, needs: v.needs };
}

function readCommand(value: unknown): PersonalCommand | null {
  if (exact(value, ['action'])?.action === 'resume') return { action: 'resume' };
  const pause = exact(value, ['action', 'until']);
  if (pause?.action === 'pause') {
    const { until } = pause;
    const known = until === null || until === 'hour' || until === 'evening' || until === 'tomorrow' || isTime(until);
    return known ? { action: 'pause', until } : null;
  }
  const v = exact(value, ['action', 'messageId', 'answer']);
  if (v?.action !== 'answer' || !isText(v.messageId, ID_MAX)) return null;
  return v.answer === 'done' || v.answer === 'later'
    ? { action: 'answer', messageId: v.messageId, answer: v.answer }
    : null;
}

function readPresence(value: unknown): Presence | null {
  const v = exact(value, ['asleep', 'onBattery', 'locked', 'idleSeconds']);
  if (v === null || typeof v.asleep !== 'boolean' || typeof v.onBattery !== 'boolean') return null;
  if (typeof v.locked !== 'boolean' || !isTime(v.idleSeconds)) return null;
  return { asleep: v.asleep, onBattery: v.onBattery, locked: v.locked, idleSeconds: v.idleSeconds };
}

/** MAIN reads what the Control Panel says. */
export function readPersonalMessage(value: unknown): PersonalControl | 'invalid' | null {
  return readEnvelope(value, PERSONAL_MESSAGE, 'control', readControl);
}

/** The Control Panel reads what MAIN says. */
export function readPersonalCommandMessage(value: unknown): PersonalCommand | 'invalid' | null {
  return readEnvelope(value, PERSONAL_COMMAND_MESSAGE, 'command', readCommand);
}

export function readPowerMessage(value: unknown): Presence | 'invalid' | null {
  return readEnvelope(value, POWER_MESSAGE, 'presence', readPresence);
}

function cutTitle(title: string): string | null {
  if (title.length <= RUNNING_MAX) return title === '' ? null : title;
  let out = '';
  for (const char of title) {
    if (out.length + char.length > RUNNING_MAX - 1) break;
    out += char;
  }
  return `${out.trimEnd()}…`;
}

/** The Control Panel's half: what MAIN said before Personal listens waits for it. */
export function createPersonalPort(post: (message: unknown) => void): {
  port: PersonalMainPort;
  command(command: PersonalCommand): void;
  presence(presence: Presence): void;
} {
  let onCommand: ((command: PersonalCommand) => void) | null = null;
  let onPresence: ((presence: Presence) => void) | null = null;
  const early: PersonalCommand[] = [];
  let last: Presence | null = null;

  return {
    port: {
      control(control) {
        const told = control.action === 'state' ? { ...control, running: cutTitle(control.running ?? '') } : control;
        post({ type: PERSONAL_MESSAGE, control: told });
      },
      onCommand(listener) {
        onCommand = listener;
        for (const command of early.splice(0)) listener(command);
      },
      onPresence(listener) {
        onPresence = listener;
        if (last !== null) listener(last);
      },
    },
    command(command) {
      if (onCommand !== null) onCommand(command);
      else if (early.length < EARLY_COMMANDS_MAX) early.push(command);
    },
    presence(presence) {
      last = presence;
      onPresence?.(presence);
    },
  };
}
