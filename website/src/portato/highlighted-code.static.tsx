// Served in place of the app's highlighted-code.tsx (src/build/portato-swap.ts). The real `HighlightedCode` starts a
// worker session and reads it with `useSyncExternalStore` and no server snapshot, so it cannot render at build time,
// and its worker must stay out of the site's scripts. No recorded answer the site draws holds a code block, so this
// one throws: a picture that draws one needs build-time syntax tokens first.

import type { CodeLang } from '@dashboard/lib/code-lang';

export function HighlightedCode({ language }: { code: string; language: CodeLang; ownText: boolean }): never {
  throw new Error(`portato: a mock draws a ${language} code block, and the site has no build-time tokens for it`);
}
