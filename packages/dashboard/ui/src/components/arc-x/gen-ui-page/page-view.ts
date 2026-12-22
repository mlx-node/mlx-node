import type { UiNode } from '@mlx-node/genui/types';

import { CHAT } from '../../../lib/chat-strings';
import { uiFence, type UiEntries, type UiFenceRef, type UiFenceState } from '../../../lib/ui-store';

/** The deepest level a view draws (`UiKids`). */
const MAX_DEPTH = 64;
const MADE_FOR_PAGE: ReadonlySet<string> = new Set(['Cover', 'Tabs', 'Route']);

/** The nodes that draw, from the top down in the order they are read. */
export function drawnNodes(fence: UiFenceState): UiNode[] {
  const out: UiNode[] = [];
  const seen = new Set<string>();
  const visit = (id: string, depth: number): void => {
    const node = fence.nodes.get(id);
    if (node === undefined || node.hidden === true || depth >= MAX_DEPTH || seen.has(id)) return;
    seen.add(id);
    out.push(node);
    for (const kid of node.kids ?? []) visit(kid, depth + 1);
  };
  for (const root of fence.meta.roots) visit(root, 0);
  return out;
}

/** A settled view that draws something. */
export function opensAsPage(fence: UiFenceState): boolean {
  return fence.meta.status === 'settled' && fence.meta.key !== undefined && drawnNodes(fence).length > 0;
}

/** A view of this kind has the button to its page in sight all the time. */
export function isMadeForPage(fence: UiFenceState): boolean {
  return drawnNodes(fence).some((node) => MADE_FOR_PAGE.has(node.tag));
}

const TITLED: ReadonlySet<string> = new Set(['Card', 'Route', 'Heading']);

/** The title of the first `Cover`, else the first one of a `Card`, a `Route` or a `Heading`. */
export function pageTitle(fence: UiFenceState): string {
  const nodes = drawnNodes(fence);
  const first = (has: (tag: string) => boolean): string | undefined => {
    for (const { tag, props, text } of nodes) {
      const title = !has(tag) ? undefined : tag === 'Heading' ? (text ?? props.text) : props.title;
      if (typeof title === 'string' && title.trim() !== '') return title.trim();
    }
    return undefined;
  };
  return first((tag) => tag === 'Cover') ?? first((tag) => TITLED.has(tag)) ?? CHAT.genui.label;
}

/** The view of an open page as it is now; undefined when it is gone or its answer was written again. */
export function pageFence(ui: UiEntries | undefined, ref: UiFenceRef): UiFenceState | undefined {
  const fence = uiFence(ui?.get(ref.entry), ref.ordinal);
  return fence !== undefined && fence.meta.key === ref.key && opensAsPage(fence) ? fence : undefined;
}
