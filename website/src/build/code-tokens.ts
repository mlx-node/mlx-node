// Serves `virtual:code-tokens`: the code blocks of src/portato/demo-code.ts in the app's syntax roles, read at build
// time the way the app's tokenizer worker reads them (packages/dashboard/ui/src/lib/code-highlight.worker.ts): Shiki's
// TextMate grammars on the JavaScript regex engine, with the app's code theme. The page gets roles and text only, so
// no tokenizer is shipped. The build stops when a block's line is no longer in the demos' source.
import { readFileSync } from 'node:fs';

import { createJavaScriptRegexEngine } from '@shikijs/engine-javascript';
import { codeToTokensBase, createShikiPrimitive, type ThemedToken } from '@shikijs/primitive';
import type { Plugin } from 'vite-plus';

import { CODE_LANGUAGES } from '../../../packages/dashboard/ui/src/lib/code-lang';
import {
  CODE_ROLES,
  codeTextMateTheme,
  codeVariable,
  type CodeRole,
} from '../../../packages/dashboard/ui/src/lib/code-theme';
import { DEMO_CODE } from '../portato/demo-code';

const ID = 'virtual:code-tokens';
const RESOLVED = '\0code-tokens';
const THEME = 'portato';

interface Token {
  role: CodeRole;
  text: string;
}

/** One line's tokens, runs of one role joined, as the worker's `lineOf`. */
function lineOf(tokens: readonly ThemedToken[], roleOf: ReadonlyMap<string, CodeRole>): Token[] {
  const line: Token[] = [];
  for (const token of tokens) {
    const role = roleOf.get(token.color ?? '') ?? 'variable';
    const last = line[line.length - 1];
    if (last !== undefined && last.role === role) last.text += token.content;
    else line.push({ role, text: token.content });
  }
  return line;
}

export function codeTokens(demos: string): Plugin {
  return {
    name: 'mlx-site-code-tokens',
    resolveId(source) {
      return source === ID ? RESOLVED : null;
    },
    async load(id) {
      if (id !== RESOLVED) return null;
      this.addWatchFile(demos);
      const source = readFileSync(demos, 'utf8');
      for (const { code } of DEMO_CODE) {
        for (const line of code.split('\n')) {
          if (!source.includes(`'${line}'`)) this.error(`code-tokens: "${line}" is not in ${demos}`);
        }
      }
      const colors = {} as Record<CodeRole, string>;
      for (const role of CODE_ROLES) colors[role] = codeVariable(role);
      const roleOf = new Map(CODE_ROLES.map((role) => [codeVariable(role), role]));
      const shiki = createShikiPrimitive({
        themes: [codeTextMateTheme(THEME, 'light', colors, 'transparent')],
        langs: [],
        engine: createJavaScriptRegexEngine({ forgiving: true }),
      });
      const loaded = new Set<string>();
      const entries: [string, Token[][]][] = [];
      for (const { language, code } of DEMO_CODE) {
        const grammar = CODE_LANGUAGES[language].grammar;
        if (!loaded.has(grammar)) {
          const module = (await import(`@shikijs/langs/${grammar}`)) as {
            default: Parameters<typeof shiki.loadLanguageSync>[0];
          };
          shiki.loadLanguageSync(module.default);
          loaded.add(grammar);
        }
        const lines = codeToTokensBase(shiki, code, { lang: grammar, theme: THEME });
        entries.push([`${language}\n${code}`, lines.map((line) => lineOf(line, roleOf))]);
      }
      return `export const TOKENS = new Map(${JSON.stringify(entries)});`;
    },
  };
}
