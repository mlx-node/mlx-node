import { routeFor } from './data/routes';
import { ogImageAlt, ogImagePath } from './og/paths';

/** The head tags of one route, built from data/routes.ts. Site-wide tags come from void.config.ts. */
export function pageHead(path: string) {
  const route = routeFor(path);
  const url = `${__SITE_URL__}${path}`;
  const shared = route.home ? route.title : `${route.title} · Portato`;
  return {
    title: route.title,
    ...(route.home ? { titleTemplate: '' } : {}),
    meta: [
      ...(route.description ? [{ name: 'description', content: route.description }] : []),
      { property: 'og:title', content: shared },
      ...(route.description ? [{ property: 'og:description', content: route.description }] : []),
      { property: 'og:image', content: `${__SITE_URL__}${ogImagePath(route)}` },
      { property: 'og:image:width', content: '1200' },
      { property: 'og:image:height', content: '630' },
      { property: 'og:image:alt', content: ogImageAlt(route) },
      ...(route.noindex ? [{ name: 'robots', content: 'noindex' }] : [{ property: 'og:url', content: url }]),
    ],
    link: route.noindex ? [] : [{ rel: 'canonical', href: url }],
  };
}
