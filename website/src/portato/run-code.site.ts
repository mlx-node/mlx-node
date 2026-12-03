// Served in place of the app's lib/run-code.ts. The app colors a Work command and a diff output; the site has no
// build-time tokens for them (src/portato/highlighted-code.static.tsx), so a mock's Work rows stay plain text.

import type { CodeLang } from '@dashboard/lib/code-lang';

export function commandLanguage(_folder: string | null): CodeLang | undefined {
  return undefined;
}

export function outputLanguage(_output: string): CodeLang | undefined {
  return undefined;
}

export function isUnifiedDiff(_text: string): boolean {
  return false;
}
