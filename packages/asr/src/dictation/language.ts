// Adapted from Voxt internal/lang and internal/compose/translate.go (Apache-2.0, see ../../NOTICE).
const englishNames = new Intl.DisplayNames('en', { type: 'language', fallback: 'none' });
const chineseNames = new Intl.DisplayNames('zh-Hans', { type: 'language', fallback: 'none' });
let codesByName: Map<string, string> | undefined;

function codeOfName(name: string): string | undefined {
  if (!codesByName) {
    codesByName = new Map([['bengali', 'bn']]);
    const letters = 'abcdefghijklmnopqrstuvwxyz';
    const codes = Array.from(letters).flatMap((a) => Array.from(letters, (b) => a + b));
    for (const code of [...codes, 'yue', 'fil']) {
      const key = englishNames.of(code)?.toLowerCase();
      if (key && !codesByName.has(key)) codesByName.set(key, new Intl.Locale(code).language);
    }
  }
  return codesByName.get(name);
}

function knownCode(tag: string): string | undefined {
  if (tag.length < 2 || tag.length > 3) return undefined;
  for (const ch of tag) if (ch < 'a' || ch > 'z') return undefined;
  const code = new Intl.Locale(tag).language;
  return englishNames.of(code) ? code : undefined;
}

/** The language code of a tag, a legacy or three-letter code, or an English name: "cmn" and "Chinese" are "zh". */
export function canonicalLanguage(tag: string): string | undefined {
  const key = tag.trim().toLowerCase().replaceAll('_', '-');
  const base = key.split('-', 1)[0];
  return knownCode(base) ?? codeOfName(key) ?? codeOfName(base);
}

/** The language's name in English or Chinese; an unknown language stays as written. */
export function languageName(tag: string, zh: boolean): string {
  const code = canonicalLanguage(tag);
  if (code === 'zh') return zh ? '中文' : 'Chinese';
  if (code === 'yue') return zh ? '粤语' : 'Cantonese';
  return (code && (zh ? chineseNames : englishNames).of(code)) || tag.trim();
}

/** Like languageName, with Simplified and Traditional Chinese apart. */
export function targetLanguageName(tag: string, zh: boolean): string {
  const [language, variant, ...rest] = tag.trim().toLowerCase().replaceAll('_', '-').split('-');
  if (language === 'zh' && variant && !rest.length) {
    if (['hant', 'tw', 'hk', 'mo'].includes(variant)) return zh ? '繁体中文' : 'Traditional Chinese';
    if (['hans', 'cn', 'sg'].includes(variant)) return zh ? '简体中文' : 'Simplified Chinese';
  }
  return languageName(tag, zh);
}

/** The ISO 15924 code of the script a language is written in. */
export function languageScript(tag: string): string | undefined {
  const code = canonicalLanguage(tag);
  if (!code) return undefined;
  for (const candidate of [tag.trim().replaceAll('_', '-'), code]) {
    try {
      const { script } = new Intl.Locale(candidate).maximize();
      if (script) return script;
    } catch {
      // A name is not a valid tag; its code is.
    }
  }
  return undefined;
}
