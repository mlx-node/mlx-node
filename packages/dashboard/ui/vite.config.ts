import { resolve } from 'node:path';

import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite-plus';

import { pdfjsAssets } from './pdfjs-assets';
import { thirdPartyLicenses } from './third-party-licenses';
import { licenseSources } from './third-party-sources';

/** markstream's optional peers, loaded by bare dynamic imports; subpaths first, the first match wins. */
const MARKSTREAM_OFF = resolve(import.meta.dirname, 'src/lib/markstream-off.ts');

const licenses = thirdPartyLicenses(licenseSources());

// No dev-server `/api` proxy: the SPA reaches the runtime over a MessagePort
// handed to it by the desktop app's preload, not over HTTP. There is no port to
// proxy to, and `vite dev` alone therefore has no backend.
export default defineConfig({
  plugins: [react(), tailwindcss(), pdfjsAssets(), licenses.main],
  resolve: {
    alias: {
      '@': resolve(import.meta.dirname, 'src'),
      // One chunk: `motion/react` would still load its `layout` and `drag` code with `import()`, after the first use.
      'motion/react': 'motion/react-sync',
      'katex/contrib/mhchem': MARKSTREAM_OFF,
      katex: MARKSTREAM_OFF,
      mermaid: MARKSTREAM_OFF,
      'stream-diffs/markstream': MARKSTREAM_OFF,
      '@terrastruct/d2': MARKSTREAM_OFF,
      '@antv/infographic': MARKSTREAM_OFF,
    },
  },
  build: {
    outDir: '../web',
    emptyOutDir: true,
    target: 'chrome140',
    cssTarget: 'chrome140',
    // markstream loads its language icons and optional peers with `import()`; the SPA ships as one chunk.
    // Match the 4 MB bundle ceiling in `__test__/pack.test.ts` (`JS_CAP_BYTES`).
    chunkSizeWarningLimit: 4000,
    rolldownOptions: { output: { codeSplitting: false } },
  },
  // The code highlighter's worker, with its grammars, is one file too (the build options above do not reach it).
  worker: { format: 'es', plugins: () => [licenses.worker], rolldownOptions: { output: { codeSplitting: false } } },
});
