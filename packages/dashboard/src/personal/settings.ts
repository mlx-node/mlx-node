/**
 * `personal/settings.json` (0600): the settings of Personal and its switches. It is a file of its own, so Off and Pause
 * work when the store does not open. Every field is checked alone: one bad value is its default, the others stay.
 */

import { randomUUID } from 'node:crypto';
import { chmodSync, closeSync, fsyncSync, mkdirSync, openSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';

import { renameSyncWithWinRetry } from '../chat/agent/address-ledger.js';
import { PERSONAL_LIMITS, type PersonalSettings, WRITING_STYLES } from './types.js';
import { isClock, isZone } from './zone-time.js';

export const PERSONAL_SETTINGS_FILE = 'settings.json';

export interface PersonalSwitches {
  on: boolean;
  /** The first run is done. It stays true when Personal is off. */
  isSetUp: boolean;
  isPaused: boolean;
  /** With `isPaused`: when it goes on by itself; null is "until I resume". */
  pausedUntil: number | null;
}

/** What the file holds. */
export interface PersonalSaved extends PersonalSwitches {
  settings: PersonalSettings;
}

export function defaultPersonalSettings(): PersonalSettings {
  return {
    agentName: 'Ada',
    userName: '',
    style: 'short',
    styleNote: '',
    language: null,
    brief: { on: true, time: '08:00', days: 'daily', wishes: '' },
    quiet: { on: true, from: '22:00', to: '07:30' },
    perDay: 8,
    timeZone: null,
    learn: true,
    modelId: null,
    onBattery: false,
    notesElsewhere: false,
  };
}

export function defaultPersonalSaved(): PersonalSaved {
  return { on: false, isSetUp: false, isPaused: false, pausedUntil: null, settings: defaultPersonalSettings() };
}

// ---- One field at a time -----------------------------------------------------------------------------------------

/** The value to keep; undefined: not one this field takes. */
type Check<T> = (value: unknown) => T | undefined;
type Shape<T> = { [Field in keyof T]: Check<T[Field]> | Shape<T[Field]> };

const isOn: Check<boolean> = (value) => (typeof value === 'boolean' ? value : undefined);

function oneOf<T extends string>(values: readonly T[]): Check<T> {
  return (value) => values.find((known) => known === value);
}

function orNull<T>(check: Check<T>): Check<T | null> {
  return (value) => (value === null ? null : check(value));
}

const clock: Check<string> = (value) => (typeof value === 'string' && isClock(value) ? value : undefined);
const zone: Check<string> = (value) => (typeof value === 'string' && isZone(value) ? value : undefined);

/** A line that goes into a prompt: a second line in it could look like one of the app's. */
function line(max: number, mayBeEmpty: boolean): Check<string> {
  return (value) => {
    if (typeof value !== 'string' || /[\p{Cc}\u2028\u2029]/u.test(value)) return undefined;
    const text = value.trim();
    return text.length <= max && (mayBeEmpty || text !== '') ? text : undefined;
  };
}

const wishes: Check<string> = (value) =>
  typeof value === 'string' && value.length <= PERSONAL_LIMITS.wishes ? value : undefined;

/** `de`, `en-GB`: in the one way to write it. */
const language: Check<string> = (value) => {
  if (typeof value !== 'string' || value.length > 35) return undefined;
  try {
    return Intl.getCanonicalLocales(value)[0];
  } catch {
    return undefined;
  }
};

const MAX_PER_DAY = 100;
const perDay: Check<number> = (value) =>
  Number.isInteger(value) && (value as number) >= 0 && (value as number) <= MAX_PER_DAY ? (value as number) : undefined;

const MAX_MODEL_ID = 400;

const SETTINGS: Shape<PersonalSettings> = {
  agentName: line(PERSONAL_LIMITS.name, false),
  userName: line(PERSONAL_LIMITS.name, true),
  style: oneOf(WRITING_STYLES),
  styleNote: line(PERSONAL_LIMITS.styleNote, true),
  language: orNull(language),
  brief: { on: isOn, time: clock, days: oneOf(['daily', 'weekdays']), wishes },
  quiet: { on: isOn, from: clock, to: clock },
  perDay,
  timeZone: orNull(zone),
  learn: isOn,
  modelId: orNull(line(MAX_MODEL_ID, false)),
  onBattery: isOn,
  notesElsewhere: isOn,
};

function fieldsOf(raw: unknown): Record<string, unknown> | null {
  return typeof raw === 'object' && raw !== null && !Array.isArray(raw) ? (raw as Record<string, unknown>) : null;
}

/** `base` with every good value of `raw`; the names of the others go to `refused`. */
function merged<T extends object>(raw: unknown, base: T, shape: Shape<T>, refused: string[], path = ''): T {
  const fields = fieldsOf(raw);
  if (fields === null) {
    refused.push(path === '' ? 'settings' : path.slice(0, -1));
    return base;
  }
  const out = { ...base };
  for (const field of Object.keys(shape) as Array<keyof T & string>) {
    if (!Object.hasOwn(fields, field) || fields[field] === undefined) continue;
    const check: unknown = shape[field];
    if (typeof check === 'function') {
      const value = (check as Check<T[typeof field]>)(fields[field]);
      if (value === undefined) refused.push(`${path}${field}`);
      else out[field] = value;
    } else {
      out[field] = merged(
        fields[field],
        base[field] as object,
        check as Shape<object>,
        refused,
        `${path}${field}.`,
      ) as T[typeof field];
    }
  }
  return out;
}

/**
 * The settings with some fields changed. A field of `brief` or `quiet` can come alone. `refused` names each value that
 * was not taken (`brief.time`): a route answers with an error then, and a file is read without it.
 */
export function changedSettings(
  base: PersonalSettings,
  patch: unknown,
): { settings: PersonalSettings; refused: string[] } {
  const refused: string[] = [];
  return { settings: merged(patch, base, SETTINGS, refused), refused };
}

// ---- The file ----------------------------------------------------------------------------------------------------

/** Text that is no JSON object reads as the defaults: Personal is off, and nothing of the user is lost by it. */
export function parsePersonalSaved(text: string): PersonalSaved {
  let raw: Record<string, unknown> | null;
  try {
    raw = fieldsOf(JSON.parse(text));
  } catch {
    raw = null;
  }
  const saved = defaultPersonalSaved();
  if (raw === null) return saved;
  const on = raw.on === true;
  const isPaused = raw.isPaused === true;
  return {
    on,
    // Personal is never on before its first run.
    isSetUp: on || raw.isSetUp === true,
    isPaused,
    pausedUntil: isPaused && Number.isSafeInteger(raw.pausedUntil) ? (raw.pausedUntil as number) : null,
    settings: changedSettings(saved.settings, raw.settings ?? {}).settings,
  };
}

/** A missing or unreadable file reads as the defaults. */
export function readPersonalSaved(path: string): PersonalSaved {
  try {
    return parsePersonalSaved(readFileSync(path, 'utf8'));
  } catch {
    return defaultPersonalSaved();
  }
}

/** The whole file or the one before it, also after a power cut. Throws when it cannot be written. */
export function writePersonalSaved(path: string, saved: PersonalSaved): void {
  const { on, isSetUp, isPaused, pausedUntil, settings } = saved;
  mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
  chmodSync(dirname(path), 0o700);
  const temp = `${path}.${randomUUID()}.tmp`;
  try {
    const file = openSync(temp, 'wx', 0o600);
    try {
      writeFileSync(file, `${JSON.stringify({ version: 1, on, isSetUp, isPaused, pausedUntil, settings }, null, 2)}\n`);
      fsyncSync(file);
    } finally {
      closeSync(file);
    }
    renameSyncWithWinRetry(temp, path);
  } finally {
    rmSync(temp, { force: true });
  }
}
