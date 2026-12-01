// Vite plugin: `virtual:portato-code-tokens` holds the syntax tokens of every code block the Portato mocks draw, made
// at build time with the app's own tokenizer setup (Shiki primitive, JavaScript regex engine, the TextMate theme of
// lib/code-theme.ts that paints each role as `var(--code-<role>)`), line by line with the grammar state carried, as
// the app's worker does. The blocks are the fenced blocks of every assistant entry of the recorded conversations
// (src/data/portato-run.ts), with the fence language read by the app's own `codeLanguage` (lib/code-lang.ts). The
// pages get plain data ({ role, text } runs, keyed by grammar + NUL + code); no Shiki code reaches the browser.
import { pathToFileURL } from 'node:url';

import { createJavaScriptRegexEngine } from '@shikijs/engine-javascript';
import { codeToTokensBase, createShikiPrimitive, getLastGrammarState } from '@shikijs/primitive';
import type { Plugin } from 'vite-plus';

import { fencedBlocks, tokenKey } from '../portato/fences.ts';

const ID = 'virtual:portato-code-tokens';
const RESOLVED = '\0' + ID;

interface Token {
  role: string;
  text: string;
}

interface Recorded {
  entries: ReadonlyArray<{ kind: string; text?: string }>;
}

export function codeTokens(options: { themeModule: string; langModule: string; dataModule: string }): Plugin {
  return {
    name: 'portato-code-tokens',
    resolveId(id) {
      return id === ID ? RESOLVED : undefined;
    },
    async load(id) {
      if (id !== RESOLVED) return undefined;
      this.addWatchFile(options.dataModule);
      const theme = await import(pathToFileURL(options.themeModule).href);
      const lang = await import(pathToFileURL(options.langModule).href);
      const data = await import(pathToFileURL(options.dataModule).href + `?t=${Date.now()}`);
      const roles: readonly string[] = theme.CODE_ROLES;
      const colors: Record<string, string> = {};
      for (const role of roles) colors[role] = theme.codeVariable(role);
      const roleOf = new Map(roles.map((role) => [theme.codeVariable(role), role]));
      const shiki = createShikiPrimitive({
        themes: [theme.codeTextMateTheme('portato', 'light', colors, 'transparent')],
        langs: [],
        engine: createJavaScriptRegexEngine({ forgiving: true }),
      });
      const blocks: Array<{ grammar: string; code: string }> = [];
      for (const conversation of Object.values(data.conversations as Record<string, Recorded>)) {
        for (const entry of conversation.entries) {
          if (entry.kind !== 'assistant' || entry.text === undefined) continue;
          for (const fence of fencedBlocks(entry.text)) {
            const language = lang.codeLanguage(fence.info);
            if (language === null || language === undefined) continue;
            blocks.push({ grammar: lang.CODE_LANGUAGES[language].grammar, code: fence.code });
          }
        }
      }
      const out: Record<string, Token[][]> = {};
      for (const block of blocks) {
        const key = tokenKey(block.grammar, block.code);
        if (out[key] !== undefined) continue;
        const grammar = (await import(`@shikijs/langs/${block.grammar}`)).default;
        shiki.loadLanguageSync(grammar);
        let state: ReturnType<typeof getLastGrammarState> | undefined;
        const lines: Token[][] = [];
        for (const text of block.code.split('\n')) {
          if (text === '') {
            lines.push([]);
            continue;
          }
          const tokens = codeToTokensBase(shiki, text, { lang: block.grammar, theme: 'portato', grammarState: state });
          const line: Token[] = [];
          for (const token of tokens[0] ?? []) {
            const role = roleOf.get(token.color ?? '') ?? 'variable';
            const last = line[line.length - 1];
            if (last !== undefined && last.role === role) last.text += token.content;
            else line.push({ role, text: token.content });
          }
          lines.push(line);
          state = getLastGrammarState(shiki, tokens) ?? state;
        }
        out[key] = lines;
      }
      return `export default ${JSON.stringify(out)};`;
    },
  };
}
