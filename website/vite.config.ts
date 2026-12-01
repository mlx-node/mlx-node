import { fileURLToPath } from 'node:url';

import tailwindcss from '@tailwindcss/vite';
import { voidMarkdown } from '@void/md/plugin';
import { voidReact } from '@void/react/plugin';
import { defineConfig } from 'vite-plus';
import { voidPlugin } from 'void';

import { codeTokens } from './src/build/code-tokens';
import { docTables } from './src/build/doc-tables';
import { portatoScope } from './src/build/portato-scope';
import { portatoSwap } from './src/build/portato-swap';
import { syntaxRoles } from './src/build/syntax-roles';
import { thirdPartyNotices } from './src/build/third-party-notices';
import { LICENSE, NOTICES } from './src/data/links';

const at = (path: string) => fileURLToPath(new URL(path, import.meta.url));

const raw = process.env.SITE_URL ?? 'https://mlx.void.app';
const SITE_URL = raw.endsWith('/') ? raw.slice(0, -1) : raw;

/** Portato's UI source: the site draws the app's real components from it, rendered at build time. */
const DASH = at('../packages/dashboard/ui/src');
/** markstream's optional peers, as the app's own build aliases them (packages/dashboard/ui/vite.config.ts). */
const MARKSTREAM_OFF = `${DASH}/lib/markstream-off.ts`;
const PORTATO_CSS = at('./src/portato/portato.css');

function isPortatoCss(file: string): boolean {
  const path = file.split('?')[0] ?? '';
  return path.startsWith(`${DASH}/`) || path === PORTATO_CSS;
}

export default defineConfig({
  plugins: [
    portatoSwap({
      root: DASH,
      swaps: {
        'shell/routes.tsx': at('./src/portato/routes-table.ts'),
        'components/arc-x/code-panel/highlighted-code.tsx': at('./src/portato/highlighted-code.static.tsx'),
      },
      forbid: ['shell/app-shell.tsx', 'shell/commands.ts', 'shell/page.tsx', 'pages/chat.tsx'],
    }),
    voidPlugin(),
    voidReact(),
    voidMarkdown({ copyLabel: 'Copy code' }),
    syntaxRoles(),
    docTables(),
    codeTokens({
      themeModule: `${DASH}/lib/code-theme.ts`,
      langModule: `${DASH}/lib/code-lang.ts`,
      dataModule: at('./src/data/portato-run.ts'),
    }),
    tailwindcss(),
    thirdPartyNotices(
      [
        {
          title: 'Arc free components (https://uiarc.dev), in src/components/arc/ and the Control Panel styles',
          file: at('./src/components/arc/LICENSE'),
        },
        // Vendored as path data, not bundled as a package, so the bundle scan cannot find it.
        {
          title:
            'Lobe Icons (https://github.com/lobehub/lobe-icons), @lobehub/icons-static-svg 1.106.0: the model maker marks, in src/components/lobe-icons/',
          file: at('./src/components/lobe-icons/LICENSE'),
        },
        // Its base styles are generated into the stylesheet, not bundled as a module.
        { title: 'tailwindcss', file: at('./node_modules/tailwindcss/LICENSE') },
      ],
      `Third-party software in this website. The mlx-node code is under the MIT license: ${LICENSE}\n\n` +
        'A few interface files are Arc Pro source under the Arc Pro license (https://uiarc.dev/license), not covered ' +
        `by the MIT license. THIRD_PARTY_NOTICES lists them: ${NOTICES}`,
    ),
  ],
  css: {
    postcss: { plugins: [portatoScope(isPortatoCss)] },
  },
  define: {
    __YEAR__: JSON.stringify(new Date().getFullYear()),
    __SITE_URL__: JSON.stringify(SITE_URL),
  },
  resolve: {
    alias: {
      '@': at('./src'),
      '@dashboard': DASH,
      'katex/contrib/mhchem': MARKSTREAM_OFF,
      katex: MARKSTREAM_OFF,
      mermaid: MARKSTREAM_OFF,
      'stream-diffs/markstream': MARKSTREAM_OFF,
      '@terrastruct/d2': MARKSTREAM_OFF,
      '@antv/infographic': MARKSTREAM_OFF,
    },
    // The app's files resolve bare imports from the repository root's node_modules: one React, one motion, one
    // router for both sides. lucide-react is left out, so the app's files keep the app's own copy.
    dedupe: ['react', 'react-dom', 'motion', 'react-router', 'react-router-dom'],
  },
});
