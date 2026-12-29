/**
 * `ROOT/imessage.json` (0600): the iMessage integration switches (`useInChat`, `useInWork`, `useInPersonal`,
 * `askBeforeWeb`) and remote-control configuration (`mode`, `selfChatGuid`, `allowedHandles`, `triggerPrefix`,
 * `debounceMs`, `targetAgent`). A missing or unreadable file reads as the safe defaults (disabled everywhere, `askBeforeWeb: true`,
 * remote control off in `self-only` mode).
 */

import { mkdir, readFile } from 'node:fs/promises';
import { dirname } from 'node:path';

import { writeFileAtomic } from '../paths.js';
import { normalizeHandle } from './normalize.js';
import {
  IMESSAGE_ALLOWED_HANDLES_MAX,
  IMESSAGE_DEBOUNCE_DEFAULT_MS,
  IMESSAGE_DEBOUNCE_MAX_MS,
  IMESSAGE_DEBOUNCE_MIN_MS,
  IMESSAGE_TRIGGER_DEFAULT,
  type IMessageRemoteControlConfig,
  type IMessageRemoteControlMode,
  type IMessageRemoteControlTarget,
} from './types.js';

export const IMESSAGE_TRIGGER_MAX = 32;
const HANDLE_MAX_CHARS = 320;
const SELF_CHAT_GUID_MAX_CHARS = 512;
const ALLOWED_HANDLES_SCAN_MAX = 512;

export interface IMessageSettings {
  version: 1;
  useInChat: boolean;
  useInWork: boolean;
  useInPersonal: boolean;
  askBeforeWeb: boolean;
  remoteControl: IMessageRemoteControlConfig;
}

export function defaultIMessageRemoteControl(): IMessageRemoteControlConfig {
  return {
    enabled: false,
    mode: 'self-only',
    selfChatGuid: null,
    allowedHandles: [],
    triggerPrefix: IMESSAGE_TRIGGER_DEFAULT,
    debounceMs: IMESSAGE_DEBOUNCE_DEFAULT_MS,
    targetAgent: 'chat',
  };
}

export function defaultIMessageSettings(): IMessageSettings {
  return {
    version: 1,
    useInChat: false,
    useInWork: false,
    useInPersonal: false,
    askBeforeWeb: true,
    remoteControl: defaultIMessageRemoteControl(),
  };
}

function hasControlChar(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 0x20 || c === 0x7f) return true;
  }
  return false;
}

/** Truncates to at most `max` UTF-16 code units without splitting a surrogate pair. */
function truncateSafe(text: string, max: number): string {
  if (text.length <= max) return text;
  let end = max;
  if (end > 0) {
    const last = text.charCodeAt(end - 1);
    if (last >= 0xd800 && last <= 0xdbff) end -= 1;
  }
  return text.slice(0, end);
}

/** Clamps debounce to `1500..3000` ms, defaulting to `2000` ms for non-finite / non-numeric input. */
export function clampDebounceMs(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return IMESSAGE_DEBOUNCE_DEFAULT_MS;
  const rounded = Math.round(value);
  if (rounded < IMESSAGE_DEBOUNCE_MIN_MS) return IMESSAGE_DEBOUNCE_MIN_MS;
  if (rounded > IMESSAGE_DEBOUNCE_MAX_MS) return IMESSAGE_DEBOUNCE_MAX_MS;
  return rounded;
}

/** Trims and caps `triggerPrefix` to 32 chars without control characters; falls back to `'/ai'` when invalid/empty. */
export function sanitizeTriggerPrefix(value: unknown): string {
  if (typeof value !== 'string') return IMESSAGE_TRIGGER_DEFAULT;
  const trimmed = value.trim();
  if (trimmed === '' || hasControlChar(trimmed)) return IMESSAGE_TRIGGER_DEFAULT;
  const cut = truncateSafe(trimmed, IMESSAGE_TRIGGER_MAX).trim();
  return cut === '' ? IMESSAGE_TRIGGER_DEFAULT : cut;
}

/** Normalizes, deduplicates, and caps `allowedHandles` at {@link IMESSAGE_ALLOWED_HANDLES_MAX}. */
export function sanitizeAllowedHandles(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  const limit = Math.min(value.length, ALLOWED_HANDLES_SCAN_MAX);
  for (let i = 0; i < limit; i++) {
    if (out.length >= IMESSAGE_ALLOWED_HANDLES_MAX) break;
    const item = value[i];
    if (typeof item !== 'string' || item.length > HANDLE_MAX_CHARS) continue;
    const trimmed = item.trim();
    if (trimmed === '' || hasControlChar(trimmed)) continue;
    const normalized = normalizeHandle(trimmed);
    if (normalized === '' || seen.has(normalized)) continue;
    seen.add(normalized);
    out.push(normalized);
  }
  return out;
}

function sanitizeSelfChatGuid(value: unknown): string | null {
  if (typeof value !== 'string' || value.length > SELF_CHAT_GUID_MAX_CHARS) return null;
  const trimmed = value.trim();
  if (trimmed === '' || hasControlChar(trimmed)) return null;
  return trimmed;
}

function sanitizeMode(value: unknown): IMessageRemoteControlMode {
  return value === 'allowlist' ? 'allowlist' : 'self-only';
}

function sanitizeTargetAgent(value: unknown): IMessageRemoteControlTarget {
  return value === 'personal' ? 'personal' : 'chat';
}

export function sanitizeRemoteControlConfig(value: unknown): IMessageRemoteControlConfig {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return defaultIMessageRemoteControl();
  }
  const r = value as Record<string, unknown>;
  return {
    enabled: r.enabled === true,
    mode: sanitizeMode(r.mode),
    selfChatGuid: sanitizeSelfChatGuid(r.selfChatGuid),
    allowedHandles: sanitizeAllowedHandles(r.allowedHandles),
    triggerPrefix: sanitizeTriggerPrefix(r.triggerPrefix),
    debounceMs: clampDebounceMs(r.debounceMs),
    targetAgent: sanitizeTargetAgent(r.targetAgent),
  };
}

/**
 * Parses `imessage.json`. Only `version: 1` with known fields survives; invalid JSON, wrong version, or unexpected
 * field values fall back to safe defaults.
 */
export function parseIMessageSettings(text: string): IMessageSettings {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return defaultIMessageSettings();
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return defaultIMessageSettings();
  const r = raw as Record<string, unknown>;
  if (r.version !== 1) return defaultIMessageSettings();
  return {
    version: 1,
    useInChat: r.useInChat === true,
    useInWork: r.useInWork === true,
    useInPersonal: r.useInPersonal === true,
    askBeforeWeb: r.askBeforeWeb !== false,
    remoteControl: sanitizeRemoteControlConfig(r.remoteControl),
  };
}

export async function readIMessageSettings(path: string): Promise<IMessageSettings> {
  try {
    return parseIMessageSettings(await readFile(path, 'utf8'));
  } catch {
    return defaultIMessageSettings();
  }
}

export async function writeIMessageSettings(path: string, settings: IMessageSettings): Promise<void> {
  const clean: IMessageSettings = {
    version: 1,
    useInChat: settings.useInChat === true,
    useInWork: settings.useInWork === true,
    useInPersonal: settings.useInPersonal === true,
    askBeforeWeb: settings.askBeforeWeb !== false,
    remoteControl: sanitizeRemoteControlConfig(settings.remoteControl),
  };
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  await writeFileAtomic(path, `${JSON.stringify(clean)}\n`);
}
