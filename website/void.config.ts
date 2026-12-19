import { defineConfig } from 'void/config';

// Runs before first paint, so a stored or OS dark theme never flashes light.
// Keep it in this file: void.config.ts cannot use the "@" alias.
const THEME_SCRIPT = `(function(){try{var t=localStorage.getItem('theme');if(t!=='light'&&t!=='dark'){t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'}document.documentElement.dataset.theme=t}catch(e){}})()`;

// The download route sends a Windows or Linux visitor that system's build, so a static "Download for Mac" link outside
// an island says that system instead. Islands are left alone: hydration would put the server text back.
// On Windows the Store link comes first (src/ui/StoreAction): `data-os` before the first paint, then its place in the DOM
// for the Tab key.
const DOWNLOAD_LABEL_SCRIPT = `(function(){var d=navigator.userAgentData,p=d&&d.platform,u=navigator.userAgent,n='';if(p){n=p==='Windows'||p==='Linux'?p:''}else if(u.indexOf('Android')<0&&u.indexOf('CrOS')<0){n=u.indexOf('Windows')>=0?'Windows':u.indexOf('Linux')>=0?'Linux':''}if(!n)return;if(n==='Windows')document.documentElement.dataset.os='windows';document.addEventListener('DOMContentLoaded',function(){var l=document.querySelectorAll('a[href="/download"]');for(var i=0;i<l.length;i++){var t=l[i].firstChild;if(!l[i].closest('[data-island]')&&t&&t.nodeType===3&&t.data==='Download for Mac')t.data='Download for '+n}if(n==='Windows')document.querySelectorAll('a[class*="_store_"]').forEach(function(a){a.parentNode.prepend(a)})})})()`;

export default defineConfig({
  output: 'static',
  // The share cards (routes/og) render with Browser Run Quick Actions, which need this date or later.
  worker: { compatibility_date: '2026-03-24' },
  routing: {
    // Chromium sends the high-entropy hints (CPU) only to an origin that asked for them on an earlier page.
    headers: { '/*': ['Accept-CH: Sec-CH-UA-Platform, Sec-CH-UA-Arch, Sec-CH-UA-Bitness'] },
    // Keeps each share card (routes/og) at the edge until the next deploy. A path with a dot (index.png) is cached
    // only by a rule without "*": '/og/*' would render the card again on every request.
    revalidate: { '/og/:card': 31536000, '/og/docs/:card': 31536000 },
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
      // og:image comes from each page's head (src/head.ts): its own card from routes/og.
      { name: 'twitter:card', content: 'summary_large_image' },
    ],
    link: [
      { rel: 'icon', type: 'image/png', sizes: '32x32', href: '/favicon-32.png' },
      { rel: 'apple-touch-icon', href: '/apple-touch-icon.png' },
    ],
    script: [{ innerHTML: THEME_SCRIPT }, { innerHTML: DOWNLOAD_LABEL_SCRIPT }],
  },
});
