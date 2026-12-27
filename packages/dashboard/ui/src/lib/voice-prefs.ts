/** What Voice input remembers. A setting of this window, kept in localStorage like the theme. */

import { useSyncExternalStore } from 'react';

export type VoiceTask = 'transcribe' | 'translate' | 'rewrite';

export interface VoicePrefs {
  /** The last task picked. */
  task: VoiceTask;
  mainLanguage: string;
  targetLanguage: string;
  /** The speech model; '' or one that is gone: the first one. */
  asr: string;
  /** Turn spoken lists and paragraphs into written ones. */
  organize: boolean;
  /** One term per line, `term=heard as=heard as`. */
  terms: string;
  /** The user's own rules for each task, added to the built-in ones. */
  rules: Record<VoiceTask, string>;
}

export const VOICE_STORAGE_KEY = 'mlx-node:voice:v1';

/** The host refuses longer ones. */
export const VOICE_TERMS_MAX = 4000;
export const VOICE_RULES_MAX = 8000;

export const VOICE_LANGUAGES = [
  'en',
  'zh-Hans',
  'zh-Hant',
  'yue',
  'ja',
  'ko',
  'es',
  'fr',
  'de',
  'it',
  'pt',
  'ru',
  'nl',
  'tr',
  'pl',
  'uk',
  'ar',
  'he',
  'hi',
  'th',
  'vi',
  'id',
  'ms',
] as const;

const names = new Intl.DisplayNames('en', { type: 'language' });

export function voiceLanguageName(code: string): string {
  return names.of(code) ?? code;
}

function isLanguage(value: unknown): value is string {
  return (VOICE_LANGUAGES as readonly unknown[]).includes(value);
}

export function isVoiceTask(value: unknown): value is VoiceTask {
  return value === 'transcribe' || value === 'translate' || value === 'rewrite';
}

/** The system's language when Voice input knows it. */
function systemLanguage(): string {
  try {
    const { language, script } = new Intl.Locale(globalThis.navigator?.language ?? 'en').maximize();
    const code = language === 'zh' ? `zh-${script === 'Hant' ? 'Hant' : 'Hans'}` : language;
    return isLanguage(code) ? code : 'en';
  } catch {
    return 'en';
  }
}

function text(value: unknown, max: number): string {
  return typeof value === 'string' ? value.slice(0, max) : '';
}

function parse(stored: string | null): VoicePrefs {
  let value: unknown = null;
  try {
    value = stored === null ? null : JSON.parse(stored);
  } catch {
    // Not ours: the defaults.
  }
  const raw = (typeof value === 'object' && value !== null ? value : {}) as Partial<Record<keyof VoicePrefs, unknown>>;
  const rules = (typeof raw.rules === 'object' && raw.rules !== null ? raw.rules : {}) as Partial<
    Record<VoiceTask, unknown>
  >;
  const mainLanguage = isLanguage(raw.mainLanguage) ? raw.mainLanguage : systemLanguage();
  return {
    task: isVoiceTask(raw.task) ? raw.task : 'transcribe',
    mainLanguage,
    targetLanguage: isLanguage(raw.targetLanguage) ? raw.targetLanguage : mainLanguage === 'en' ? 'es' : 'en',
    asr: text(raw.asr, 512),
    organize: raw.organize === true,
    terms: text(raw.terms, VOICE_TERMS_MAX),
    rules: {
      transcribe: text(rules.transcribe, VOICE_RULES_MAX),
      translate: text(rules.translate, VOICE_RULES_MAX),
      rewrite: text(rules.rewrite, VOICE_RULES_MAX),
    },
  };
}

const listeners = new Set<() => void>();
/** Kept here too, so typing in a setting works where nothing can be stored. */
let held: VoicePrefs | null = null;

export function readVoicePrefs(): VoicePrefs {
  if (held !== null) return held;
  let stored: string | null = null;
  try {
    stored = globalThis.localStorage?.getItem(VOICE_STORAGE_KEY) ?? null;
  } catch {
    // The defaults.
  }
  held = parse(stored);
  return held;
}

function notify(): void {
  for (const listener of listeners) listener();
}

export function updateVoicePrefs(patch: Partial<VoicePrefs>): void {
  held = { ...readVoicePrefs(), ...patch };
  try {
    globalThis.localStorage?.setItem(VOICE_STORAGE_KEY, JSON.stringify(held));
  } catch {
    // A choice that cannot be stored is lost on reload.
  }
  notify();
}

function onStorage(event: StorageEvent): void {
  if (event.key !== null && event.key !== VOICE_STORAGE_KEY) return;
  held = null;
  notify();
}

function subscribe(listener: () => void): () => void {
  if (listeners.size === 0) window.addEventListener('storage', onStorage);
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size > 0) return;
    window.removeEventListener('storage', onStorage);
    // Another window's change is not heard from here on: the next reader reads the store again.
    held = null;
  };
}

export function useVoicePrefs(): VoicePrefs {
  return useSyncExternalStore(subscribe, readVoicePrefs, readVoicePrefs);
}
