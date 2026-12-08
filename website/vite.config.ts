import { fileURLToPath } from 'node:url';

import tailwindcss from '@tailwindcss/vite';
import { voidMarkdown } from '@void/md/plugin';
import { voidReact } from '@void/react/plugin';
import { defineConfig } from 'vite-plus';
import { voidPlugin } from 'void';

import { codeTokens } from './src/build/code-tokens';
import { crawlFiles } from './src/build/crawl-files';
import { docTables } from './src/build/doc-tables';
import { islandHtml } from './src/build/island-html';
import { portatoClock } from './src/build/portato-clock';
import { portatoScope } from './src/build/portato-scope';
import { portatoSwap } from './src/build/portato-swap';
import { syntaxRoles } from './src/build/syntax-roles';
import { thirdPartyNotices } from './src/build/third-party-notices';
import { LICENSE, NOTICES } from './src/data/links';

const at = (path: string) => fileURLToPath(new URL(path, import.meta.url));

const raw = process.env.SITE_URL ?? 'https://portato.si';
const SITE_URL = raw.endsWith('/') ? raw.slice(0, -1) : raw;

/** Portato's UI source: the site draws the app's real components from it, rendered at build time. */
const DASH = at('../packages/dashboard/ui/src');
/** markstream's optional peers, as the app's own build aliases them (packages/dashboard/ui/vite.config.ts). */
const MARKSTREAM_OFF = `${DASH}/lib/markstream-off.ts`;
const PORTATO_CSS = at('./src/portato/portato.css');
/** The app's demo styles of past highlights, moved here: scoped as the app's own. */
const PAST_DEMOS_CSS = at('./src/portato/past-demos.module.css');

function isPortatoCss(file: string): boolean {
  const path = file.split('?')[0] ?? '';
  return path.startsWith(`${DASH}/`) || path === PORTATO_CSS || path === PAST_DEMOS_CSS;
}

export default defineConfig({
  plugins: [
    portatoSwap({
      root: DASH,
      swaps: {
        // routes.tsx imports every page of the app; highlighted-code.tsx starts a worker.
        'shell/routes.tsx': at('./src/portato/routes-table.ts'),
        'components/arc-x/code-panel/highlighted-code.tsx': at('./src/portato/highlighted-code.static.tsx'),
        // A Work row's command and diff output would ask for syntax colors the site cannot draw at build time.
        'lib/run-code.ts': at('./src/portato/run-code.site.ts'),
        // A sent picture's tiles: the app's own, read from the site's copies, and marked for the picture island.
        'components/arc-x/image-tile/image-tile.tsx': at('./src/portato/image-tile.site.tsx'),
        'components/arc-x/picture-strip/picture-strip.tsx': at('./src/portato/picture-strip.site.ts'),
        // The Control Panel pictures of /panel-frame: answers from src/data/control-panel.json, no runtime.
        'lib/use-api.ts': at('./src/portato/cp/use-api.mock.ts'),
        'lib/live.ts': at('./src/portato/cp/live.mock.ts'),
        'components/turn-drawer.tsx': at('./src/portato/cp/turn-drawer.mock.tsx'),
        'shell/host-switcher.tsx': at('./src/portato/cp/host-switcher.mock.tsx'),
      },
      forbid: ['shell/app-shell.tsx', 'shell/commands.ts', 'pages/chat.tsx'],
      // The app's hover cards, dialogs and tooltips portal into a `.portato` layer, where the app's styles apply.
      packages: { '@radix-ui/react-portal': at('./src/portato/portal.site.tsx') },
    }),
    islandHtml(),
    codeTokens(at('src/portato/past-demos.tsx')),
    portatoClock({
      root: DASH,
      files: ['lib/format.ts', 'lib/range.ts', 'pages/overview.tsx', 'pages/overview/token-activity.tsx'],
      clock: at('./src/portato/cp/clock.ts'),
    }),
    voidPlugin(),
    voidReact(),
    voidMarkdown({ copyLabel: 'Copy code' }),
    syntaxRoles(),
    docTables(),
    crawlFiles(SITE_URL),
    tailwindcss(),
    thirdPartyNotices(
      [
        {
          title:
            'Arc free components (https://uiarc.dev), in src/components/arc/, the Control Panel styles, the Control Panel components of /panel-frame, the photo tile, the permission mode picker and the counting stat tiles of /',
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
      // These packages ship no license file; the app's build keeps their texts in the same folder.
      {
        'react-remove-scroll-bar': at('../packages/dashboard/ui/license-overrides/react-remove-scroll-bar.txt'),
        'markstream-react': at('../packages/dashboard/ui/license-overrides/markstream-react.txt'),
        'markstream-core': at('../packages/dashboard/ui/license-overrides/markstream-core.txt'),
        'stream-markdown-parser': at('../packages/dashboard/ui/license-overrides/stream-markdown-parser.txt'),
      },
    ),
  ],
  css: {
    postcss: { plugins: [portatoScope(isPortatoCss)] },
  },
  // Kept out of the dev server's dependency bundles, so the `packages` swap above reaches Radix's own imports of it.
  optimizeDeps: { exclude: ['@radix-ui/react-portal'] },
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
