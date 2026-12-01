// Served in place of the app's highlighted-code.tsx (src/build/portato-swap.ts). The real `HighlightedCode` starts a
// worker session and reads it with `useSyncExternalStore` and no server snapshot, so it cannot render at build time.
// This one looks the block up in the build-time tokens (src/build/code-tokens.ts) and draws them with the app's own
// line renderer, `CodeLines`, imported from the real file (the swap is skipped for this importer). A block with no
// tokens throws, so a build can never ship an uncolored block.

import { CodeLines } from '@dashboard/components/arc-x/code-panel/highlighted-code';
import type { CodeLine, CodeView } from '@dashboard/lib/code-highlight';
import { CODE_LANGUAGES, type CodeLang } from '@dashboard/lib/code-lang';
import type { ReactNode } from 'react';
import TOKENS from 'virtual:portato-code-tokens';

/** The app's chunk size (lib/code-highlight.ts CODE_CHUNK_LINES); chunks add no markup, so it only groups. */
const CHUNK_LINES = 64;

/** `lines`: one entry per line of `code` split on line feeds, as the worker gives them once it has seen every line. */
function viewOf(code: string, lines: readonly CodeLine[]): CodeView {
  const finished = lines.slice(0, -1);
  const chunks: CodeLine[][] = [];
  for (let at = 0; at < finished.length; at += CHUNK_LINES) chunks.push(finished.slice(at, at + CHUNK_LINES));
  const last = lines[lines.length - 1];
  return { chunks, tail: !code.endsWith('\n') && last !== undefined ? last : null, rest: '' };
}

export function HighlightedCode({ code, language }: { code: string; language: CodeLang; ownText: boolean }): ReactNode {
  const grammar = CODE_LANGUAGES[language].grammar;
  const lines = (TOKENS as Record<string, CodeLine[] | undefined>)[`${grammar}\u0000${code}`];
  if (lines === undefined) {
    throw new Error(
      `portato: no build-time tokens for a ${grammar} block that starts ${JSON.stringify(code.slice(0, 48))}. ` +
        'Only fenced blocks of the recorded answers in src/data/portato-run.json have tokens.',
    );
  }
  return <CodeLines view={viewOf(code, lines)} />;
}
