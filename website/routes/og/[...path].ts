import { defineHandler } from 'void';
import { renderOgImage } from 'void/image';

import { OG_FONTS, ogCard } from '../../src/og/card';
import { FALLBACK_IMAGE, routeForOgImage } from '../../src/og/paths';

/**
 * Each page's share card (src/og/card.ts), drawn by Browser Run on the first request. The edge keeps it until the
 * next deploy, so a deploy draws each card about once. A failed render sends the static card and is not kept.
 */
export const GET = defineHandler(async (c) => {
  const route = routeForOgImage(c.req.param('path') ?? '');
  if (!route) return c.notFound();
  try {
    const png = await renderOgImage(ogCard(route, new URL(c.req.url).origin), { fonts: OG_FONTS, font: 'Inter' });
    return new Response(png, {
      headers: { 'Content-Type': 'image/png', 'Cache-Control': 'public, max-age=86400', 'x-revalidate': '31536000' },
    });
  } catch (error) {
    console.error(`og card ${route.path}:`, error);
    return new Response(null, {
      status: 302,
      headers: { Location: FALLBACK_IMAGE, 'Cache-Control': 'no-store', 'x-revalidate': '0' },
    });
  }
});
