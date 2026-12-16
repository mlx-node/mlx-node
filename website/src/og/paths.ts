// scripts/check-site.mjs imports this file in plain Node: relative imports with their extension, no "@" alias.
import { type RouteMeta, routes } from '../data/routes.ts';

/** The share image of a page that search engines skip, and the fallback when a card fails to render. */
export const FALLBACK_IMAGE = '/og.png';

export const HOME_IMAGE_ALT =
  'Portato: run local models on your own device. A desktop app for chat and coding work, with an iPhone app, on an Apple Silicon Mac, an NVIDIA DGX Spark or an NVIDIA RTX Spark.';

/** The card route of a page: `/` is `/og/index.png`, `/docs/lm` is `/og/docs/lm.png`. */
export function ogImagePath(route: RouteMeta): string {
  if (route.noindex) return FALLBACK_IMAGE;
  return `/og${route.path === '/' ? '/index' : route.path}.png`;
}

export function ogImageAlt(route: RouteMeta): string {
  if (route.home || route.noindex) return HOME_IMAGE_ALT;
  return route.description ? `${route.title}. ${route.description}` : route.title;
}

/** The page a card URL names, from the part after `/og/`; null for anything else. */
export function routeForOgImage(rest: string): RouteMeta | null {
  return routes.find((route) => !route.noindex && ogImagePath(route) === `/og/${rest}`) ?? null;
}
