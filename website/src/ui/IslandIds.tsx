import { Fragment, type ReactNode } from 'react';
import { render } from 'virtual:island-html';

const ROOT = { display: 'contents' } as const;

/** One slot per island that uses ids; two islands on one page must not share a slot. */
const SLOTS = {
  'site-top': 1,
  'site-bottom': 2,
  faq: 3,
  measured: 4,
  models: 5,
  closing: 6,
  libraries: 7,
  'control-panel': 8,
  'mode-picker': 9,
  'engine-command': 10,
  'whats-new': 11,
  changelog: 12,
  toc: 13,
  'hero-modes': 14,
  'phone-steps': 15,
} as const;

export type IslandName = keyof typeof SLOTS;

/**
 * React writes a preload link for a root's first images ahead of its HTML. The island's root in the browser has no such
 * element, so they go; each image is in the HTML right after them anyway.
 */
export function withoutPreloads(html: string): string {
  let at = 0;
  while (html.startsWith('<link', at)) {
    const end = html.indexOf('>', at);
    if (end < 0) break;
    at = end + 1;
  }
  return html.slice(at);
}

/**
 * Void renders an island inside the whole page on the server but hydrates it in the browser as a root of its own, so
 * React's useId gives different ids on the two sides (the hydration mismatch of every island with an id in it). On the
 * server this draws the island's content as a root of its own too, so its ids are the browser's. Every root starts its
 * ids from the same place, so the content sits at its island's own index of a list: useId counts that position, and
 * two islands of a page never share an id. It must be the island's outermost element, with no component above it that
 * calls useId.
 */
export function IslandIds({ name, children }: { name: IslandName; children: ReactNode }) {
  const scoped: ReactNode[] = Array.from({ length: SLOTS[name] }, () => null);
  scoped.push(<Fragment key="island">{children}</Fragment>);
  if (render !== null)
    return <div style={ROOT} dangerouslySetInnerHTML={{ __html: withoutPreloads(render(scoped)) }} />;
  return <div style={ROOT}>{scoped}</div>;
}
