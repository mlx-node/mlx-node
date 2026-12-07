import type { CodeLang } from '@dashboard/lib/code-lang';

/**
 * The code blocks the site's demos draw (GAME_CODE of the code-preview demo in src/portato/past-demos.tsx), as
 * written there. The build colors them (src/build/code-tokens.ts) and stops if a line is no longer in that file.
 */
export const DEMO_CODE: ReadonlyArray<{ language: CodeLang; code: string }> = [
  {
    language: 'html',
    code: ['<html>', '<body>', '<canvas></canvas>', '<script>', '  hop(); hop();', '</script>'].join('\n'),
  },
];
