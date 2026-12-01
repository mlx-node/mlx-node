// Draws public/og.png, the one share image of the site (spec E6): satori lays it out as SVG, resvg renders the PNG.
// Run from website/ after changing the text, the app icon or the logo: `node scripts/og.mjs`. Commit the PNG.
// No screenshot is used, so new captures do not need a new image.
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';

import { Resvg } from '@resvg/resvg-js';
import satori from 'satori';

const WIDTH = 1200;
const HEIGHT = 630;
const LOGO_HEIGHT = 40;

const require = createRequire(import.meta.url);
const file = (path) => readFileSync(new URL(path, import.meta.url));
const dataUri = (type, bytes) => `data:${type};base64,${Buffer.from(bytes).toString('base64')}`;

// satori reads WOFF, not WOFF2, so the static 5.3.0 packages supply the two faces.
const geist = readFileSync(require.resolve('@fontsource/geist/files/geist-latin-500-normal.woff'));
const inter = readFileSync(require.resolve('@fontsource/inter/files/inter-latin-400-normal.woff'));

// The app icon (a copy of packages/desktop/build/icon.png) and the wordmark drawn for dark pages (M and L in #f2f2f2).
const icon = dataUri('image/png', file('../public/portato-icon.png'));
const logoSvg = file('../../images/logo-dark.svg');
const logo = dataUri('image/svg+xml', logoSvg);
const logoWidth = Math.round((LOGO_HEIGHT * 828) / 226);

const h = (type, style, children) => ({ type, props: { style, children } });
const img = (src, width, height, style) => ({ type: 'img', props: { src, width, height, style } });

const tree = h(
  'div',
  {
    position: 'relative',
    display: 'flex',
    width: WIDTH,
    height: HEIGHT,
    background: '#141414',
  },
  [
    h('div', { position: 'absolute', left: 72, top: 72, display: 'flex', alignItems: 'center', gap: 28 }, [
      img(icon, 88, 88, { borderRadius: 20 }),
      h('div', { fontFamily: 'Geist', fontSize: 52, fontWeight: 500, color: '#f2f2f2', letterSpacing: -1 }, 'Portato'),
    ]),
    h(
      'div',
      {
        position: 'absolute',
        left: 72,
        top: 236,
        fontFamily: 'Geist',
        fontSize: 76,
        fontWeight: 500,
        lineHeight: 1.1,
        letterSpacing: -2,
        color: '#f2f2f2',
      },
      'Run local models on your Mac',
    ),
    h(
      'div',
      {
        position: 'absolute',
        left: 72,
        top: 340,
        maxWidth: 900,
        fontFamily: 'Inter',
        fontSize: 32,
        fontWeight: 400,
        lineHeight: 1.4,
        color: '#b4b4b4',
      },
      'A menu bar app for chat and coding work, built on the open source mlx-node engine.',
    ),
    img(logo, logoWidth, LOGO_HEIGHT, { position: 'absolute', left: 72, top: 500 }),
  ],
);

const svg = await satori(tree, {
  width: WIDTH,
  height: HEIGHT,
  fonts: [
    { name: 'Geist', data: geist, weight: 500, style: 'normal' },
    { name: 'Inter', data: inter, weight: 400, style: 'normal' },
  ],
});

const png = new Resvg(svg, { fitTo: { mode: 'width', value: WIDTH }, font: { loadSystemFonts: false } })
  .render()
  .asPng();
writeFileSync(new URL('../public/og.png', import.meta.url), png);
console.log(`public/og.png ${WIDTH} x ${HEIGHT}, ${png.length} bytes`);
