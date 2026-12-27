// Adapted from Voxt internal/session and omni (Apache-2.0, see ../../NOTICE).
import { isKana } from './characters.js';
import type { DictationSettings } from './compose.js';
import { canonicalLanguage, languageScript } from './language.js';
import { recognizerPrompt, replaceAliases } from './terms.js';

/** A speech model as `/v1/models` lists it. */
export interface SpeechModel {
  id: string;
  capabilities?: { family?: string; languages?: readonly string[] };
}

type Speaker = Pick<DictationSettings, 'mainLanguage' | 'glossary'>;

/** The one speech family of the server that answers 400 to a prompt. */
const NO_PROMPT_FAMILY = 'cohere_asr_v2';

/**
 * Qwen3-ASR takes many short sentences in these languages for English and writes an English translation. A hint ends
 * that, but then English speech can come back translated too, so the languages that it hears right get no hint.
 */
const HINTED = ['zh', 'yue', 'ja', 'ko'];

/** Voxt's limit, up to the most the server takes. Its own limit is 10 tokens a second, and Hindi needs more. */
const tokenLimit = (seconds: number) => Math.min(16_384, Math.max(256, Math.ceil(seconds * 28) + 64));

/** The language to name to the speech model; undefined lets it hear the language itself. */
export function recognizerLanguage(mainLanguage = '', known?: readonly string[]): string | undefined {
  const code = canonicalLanguage(mainLanguage);
  return code && HINTED.includes(code) && (known?.includes(code) ?? true) ? code : undefined;
}

/** The body of a `/v1/audio/transcriptions` request. The clip is a WAV of 16 kHz mono PCM16; a richer one only gets a higher token limit. */
export function transcriptionForm(clip: Uint8Array<ArrayBuffer>, model: SpeechModel, speaker: Speaker): FormData {
  const { family, languages } = model.capabilities ?? {};
  const form = new FormData();
  form.set('model', model.id);
  const prompt = family === NO_PROMPT_FAMILY ? undefined : recognizerPrompt(speaker.glossary);
  if (prompt) form.set('prompt', prompt);
  const language = recognizerLanguage(speaker.mainLanguage, languages);
  if (language) form.set('language', language);
  form.set('sampling', JSON.stringify({ max_tokens: tokenLimit(clip.length / 32_000) }));
  form.set('file', new Blob([clip], { type: 'audio/wav' }), 'dictation.wav');
  return form;
}

type Convert = (text: string) => string;
const converters = new Map<'tw' | 'hk', Promise<Convert>>();

/** Speech models write Chinese in Simplified characters. Kana shows that a text is Japanese, whose characters stay. */
async function inScript(text: string, mainLanguage = ''): Promise<string> {
  const code = canonicalLanguage(mainLanguage);
  if ((code !== 'zh' && code !== 'yue') || languageScript(mainLanguage) !== 'Hant') return text;
  if (Array.from(text).some(isKana)) return text;
  const to = code === 'yue' ? 'hk' : 'tw';
  let converter = converters.get(to);
  if (!converter) {
    converter = import('opencc-js/cn2t').then(({ Converter }) => Converter({ from: 'cn', to }));
    converters.set(to, converter);
  }
  return (await converter)(text);
}

/** What the speech model heard, as the user writes it: in their Chinese script and with the terms for their aliases. */
export async function writeHeard(text: string, { mainLanguage, glossary }: Speaker): Promise<string> {
  return replaceAliases(await inScript(text, mainLanguage), glossary);
}
