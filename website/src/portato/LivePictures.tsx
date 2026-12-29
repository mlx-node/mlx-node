import { useEffect } from 'react';
import { createPortal, flushSync } from 'react-dom';
import { createRoot, type Root } from 'react-dom/client';

import { AppImageTiles, type ImageTilesProps, TILES_ATTRIBUTE } from './image-tile.site';
import { sitePictures } from './picture-strip.site';
import { LIVE_ATTRIBUTE } from './portal.site';

/**
 * Makes one list of an inert picture the only live part of it: the picture's root loses `inert` and every element
 * beside the path from the root down to the list gains it. Above the root, a wrapper that presented the picture as one
 * image (`role="img"`, the Chat and Work windows) or hid it (`aria-hidden`, a bento cell) now holds a control, so it becomes a group or
 * stops hiding; its inert parts stay out of the accessibility tree.
 */
function openPath(list: Element): void {
  const scope = list.closest('[inert]');
  if (scope === null) return;
  scope.removeAttribute('inert');
  for (let node: Element = list; node !== scope;) {
    const parent: Element = node.parentElement!;
    for (const sibling of parent.children) if (sibling !== node) sibling.setAttribute('inert', '');
    node = parent;
  }
  for (let at = scope.parentElement; at !== null; at = at.parentElement) {
    if (at.getAttribute('role') === 'img') at.setAttribute('role', 'group');
    if (at.getAttribute('aria-hidden') === 'true') at.removeAttribute('aria-hidden');
  }
}

/**
 * The picture island of /. It draws nothing itself: once the page is idle it draws the app's live
 * `ImageTiles` (hover card, viewer, Copy) in each list where a mock drew static ones (image-tile.site.tsx), with the
 * props those were drawn with, and removes the static ones in the same frame. The other items of the list stay inert.
 * The bytes behind Copy are read on the first pointer or focus in the list.
 */
export default function LivePictures() {
  useEffect(() => {
    const roots: Root[] = [];
    let gone = false;
    // A microtask, still before the next paint: flushSync inside an effect does not flush.
    queueMicrotask(() => {
      if (!gone) roots.push(...drawLive());
    });
    return () => {
      gone = true;
      for (const root of roots) root.unmount();
    };
  }, []);
  return null;
}

function drawLive(): Root[] {
  const roots: Root[] = [];
  for (const marker of document.querySelectorAll<HTMLTemplateElement>(`template[${TILES_ATTRIBUTE}]`)) {
    const list = marker.parentElement;
    // An earlier frame of a bento picture (Stage.tsx) shows only while its play runs: its tile stays a picture.
    if (list === null || marker.closest('[data-frame]:not([data-frame="final"])') !== null) continue;
    const props = JSON.parse(marker.getAttribute(TILES_ATTRIBUTE)!) as ImageTilesProps;
    const drawn: Element[] = [];
    for (let at = marker.nextElementSibling; drawn.length < props.images.length; at = at.nextElementSibling) {
      if (at?.getAttribute('role') !== 'listitem')
        throw new Error('portato: a tile marker is not followed by its tiles');
      drawn.push(at);
    }
    openPath(list);
    for (const item of list.children) if (item !== marker) item.setAttribute('inert', '');
    list.setAttribute(LIVE_ATTRIBUTE, '');
    const read = (): void => {
      for (const image of props.images) sitePictures.read(image.bytes);
    };
    list.addEventListener('pointerover', read, { once: true });
    list.addEventListener('focusin', read, { once: true });
    const root = createRoot(document.createElement('div'));
    flushSync(() => root.render(createPortal(<AppImageTiles {...props} />, list)));
    for (const item of drawn) item.remove();
    roots.push(root);
  }
  return roots;
}
