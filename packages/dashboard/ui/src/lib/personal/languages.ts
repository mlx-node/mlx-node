/** The languages a message nobody asked for can be in, each by its own name. */

const TAGS = [
  'cs',
  'da',
  'de',
  'el',
  'en-GB',
  'en-US',
  'es',
  'fi',
  'fr',
  'hi',
  'hr',
  'hu',
  'id',
  'it',
  'ja',
  'ko',
  'nb',
  'nl',
  'pl',
  'pt-BR',
  'pt-PT',
  'ro',
  'sl',
  'sv',
  'tr',
  'uk',
  'vi',
  'zh-Hans',
  'zh-Hant',
] as const;

export function languageName(tag: string): string {
  let name: string | undefined;
  try {
    name = new Intl.DisplayNames([tag], { type: 'language' }).of(tag);
  } catch {
    return tag;
  }
  return name === undefined ? tag : name.charAt(0).toLocaleUpperCase(tag) + name.slice(1);
}

export const LANGUAGES: ReadonlyArray<{ value: string; label: string }> = TAGS.map((value) => ({
  value,
  label: languageName(value),
}));
