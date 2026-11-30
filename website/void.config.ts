import { defineConfig } from 'void/config';

const raw = process.env.SITE_URL ?? 'https://mlx.void.app';
const SITE_URL = raw.endsWith('/') ? raw.slice(0, -1) : raw;

// Runs before first paint, so a stored or OS dark theme never flashes light.
// Keep it in this file: void.config.ts cannot use the "@" alias.
const THEME_SCRIPT = `(function(){try{var t=localStorage.getItem('theme');if(t!=='light'&&t!=='dark'){t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'}document.documentElement.dataset.theme=t}catch(e){}})()`;

export default defineConfig({
  output: 'static',
  inference: { build: 'node scripts/syntax-palette.mjs && vp build' },
  head: {
    htmlAttrs: { lang: 'en' },
    titleTemplate: '%s · mlx-node',
    meta: [
      { charset: 'utf-8' },
      { name: 'viewport', content: 'width=device-width, initial-scale=1' },
      { property: 'og:site_name', content: 'mlx-node' },
      { property: 'og:type', content: 'website' },
      { property: 'og:image', content: `${SITE_URL}/og.png` },
      { property: 'og:image:width', content: '1200' },
      { property: 'og:image:height', content: '630' },
      { property: 'og:image:alt', content: 'Portato: run local models on your Mac. Built on mlx-node.' },
      { name: 'twitter:card', content: 'summary_large_image' },
      { name: 'twitter:image', content: `${SITE_URL}/og.png` },
    ],
    link: [
      { rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' },
      { rel: 'icon', type: 'image/png', sizes: '32x32', href: '/favicon-32.png' },
      { rel: 'apple-touch-icon', href: '/apple-touch-icon.png' },
    ],
    script: [{ innerHTML: THEME_SCRIPT }],
  },
});
