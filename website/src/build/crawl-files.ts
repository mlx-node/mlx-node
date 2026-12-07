// Writes dist/client/sitemap.xml and dist/client/robots.txt from src/data/routes.ts and SITE_URL, and serves the same
// two files from the dev server. The sitemap lists every route without `noindex`. robots.txt keeps crawlers off
// /download: it is a redirect that counts each GET as a download.
import type { Plugin } from 'vite-plus';

import { routes } from '../data/routes';

const escapeXml = (text: string): string => {
  let out = '';
  for (const ch of text) {
    if (ch === '&') out += '&amp;';
    else if (ch === '<') out += '&lt;';
    else if (ch === '>') out += '&gt;';
    else if (ch === '"') out += '&quot;';
    else if (ch === "'") out += '&apos;';
    else out += ch;
  }
  return out;
};

export function sitemapXml(siteUrl: string): string {
  const urls = routes
    .filter((route) => !route.noindex)
    .map((route) => `  <url><loc>${escapeXml(`${siteUrl}${route.path}`)}</loc></url>`);
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.join('\n')}\n</urlset>\n`;
}

export function robotsTxt(siteUrl: string): string {
  return `User-agent: *\nAllow: /\nDisallow: /download\n\nSitemap: ${siteUrl}/sitemap.xml\n`;
}

export function crawlFiles(siteUrl: string): Plugin {
  const files: Record<string, { type: string; body: () => string }> = {
    '/sitemap.xml': { type: 'application/xml; charset=utf-8', body: () => sitemapXml(siteUrl) },
    '/robots.txt': { type: 'text/plain; charset=utf-8', body: () => robotsTxt(siteUrl) },
  };
  return {
    name: 'mlx-site-crawl-files',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const file = files[(req.url ?? '').split('?')[0] ?? ''];
        if (file === undefined) return next();
        res.setHeader('Content-Type', file.type);
        res.end(file.body());
      });
    },
    generateBundle() {
      if (this.environment.name !== 'client') return;
      for (const [path, file] of Object.entries(files)) {
        this.emitFile({ type: 'asset', fileName: path.slice(1), source: file.body() });
      }
    },
  };
}
