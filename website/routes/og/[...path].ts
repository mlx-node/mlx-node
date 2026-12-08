import { defineHandler } from 'void';
import { renderOgImage } from 'void/image';

import { OG_FONTS, ogCard } from '../../src/og/card';
import { FALLBACK_IMAGE, routeForOgImage } from '../../src/og/paths';

/**
 * Each page's share card (src/og/card.ts), drawn by Browser Run on a cache miss. The revalidate rules in
 * void.config.ts keep it at the edge until the next deploy. A failed render sends the static card and is not kept.
 */
export const GET = defineHandler(async (c) => {
  const route = routeForOgImage(c.req.param('path') ?? '');
  if (!route) return c.notFound();
  // Hono runs this GET handler for HEAD too, and the edge cache serves GET only: a HEAD must not render.
  if (c.req.method === 'HEAD') return new Response(null, { headers: { 'Content-Type': 'image/png' } });
  try {
    const png = await renderOgImage(ogCard(route, new URL(c.req.url).origin), { fonts: OG_FONTS, font: 'Inter' });
    return new Response(png, {
      headers: { 'Content-Type': 'image/png', 'Cache-Control': 'public, max-age=86400' },
    });
  } catch (error) {
    console.error(`og card ${route.path}:`, error);
    return new Response(null, {
      status: 302,
      headers: { Location: FALLBACK_IMAGE, 'Cache-Control': 'no-store', 'x-revalidate': '0' },
    });
  }
});
