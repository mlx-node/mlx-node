import { defineConfig } from 'void/config';

const raw = process.env.SITE_URL ?? 'https://portato.si';
const SITE_URL = raw.endsWith('/') ? raw.slice(0, -1) : raw;

// Runs before first paint, so a stored or OS dark theme never flashes light.
// Keep it in this file: void.config.ts cannot use the "@" alias.
const THEME_SCRIPT = `(function(){try{var t=localStorage.getItem('theme');if(t!=='light'&&t!=='dark'){t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'}document.documentElement.dataset.theme=t}catch(e){}})()`;

// The download route sends a Windows or Linux visitor that system's build, so a static "Download for Mac" link outside
// an island says that system instead. Islands are left alone: hydration would put the server text back.
const DOWNLOAD_LABEL_SCRIPT = `(function(){var d=navigator.userAgentData,p=d&&d.platform,u=navigator.userAgent,n='';if(p){n=p==='Windows'||p==='Linux'?p:''}else if(u.indexOf('Android')<0&&u.indexOf('CrOS')<0){n=u.indexOf('Windows')>=0?'Windows':u.indexOf('Linux')>=0?'Linux':''}if(!n)return;document.addEventListener('DOMContentLoaded',function(){var l=document.querySelectorAll('a[href="/download"]');for(var i=0;i<l.length;i++){var t=l[i].firstChild;if(!l[i].closest('[data-island]')&&t&&t.nodeType===3&&t.data==='Download for Mac')t.data='Download for '+n}})})()`;

export default defineConfig({
  output: 'static',
  routing: {
    // Chromium sends the high-entropy hints (CPU) only to an origin that asked for them on an earlier page.
    headers: { '/*': ['Accept-CH: Sec-CH-UA-Platform, Sec-CH-UA-Arch, Sec-CH-UA-Bitness'] },
  },
  inference: { build: 'node scripts/syntax-palette.mjs && vp build' },
  head: {
    htmlAttrs: { lang: 'en' },
    titleTemplate: '%s · Portato',
    meta: [
      { charset: 'utf-8' },
      { name: 'viewport', content: 'width=device-width, initial-scale=1' },
      { property: 'og:site_name', content: 'Portato' },
      { property: 'og:type', content: 'website' },
      { property: 'og:image', content: `${SITE_URL}/og.png` },
      { property: 'og:image:width', content: '1200' },
      { property: 'og:image:height', content: '630' },
      {
        property: 'og:image:alt',
        content:
          'Portato: run local models on your Mac. A menu bar app for chat and coding work with models that run on your own Mac.',
      },
      { name: 'twitter:card', content: 'summary_large_image' },
      { name: 'twitter:image', content: `${SITE_URL}/og.png` },
    ],
    link: [
      { rel: 'icon', type: 'image/png', sizes: '32x32', href: '/favicon-32.png' },
      { rel: 'apple-touch-icon', href: '/apple-touch-icon.png' },
    ],
    script: [{ innerHTML: THEME_SCRIPT }, { innerHTML: DOWNLOAD_LABEL_SCRIPT }],
  },
});
