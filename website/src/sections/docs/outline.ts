export interface OutlineItem {
  id: string;
  label: string;
  level: 1 | 2;
}

/**
 * The outline of a docs page from the @void/md/pages heading list. That list is built without the attribute plugin,
 * so a pinned heading arrives as "Text {#id}" with a slug made of both: take the id from the braces and cut them off.
 * Depth 2 becomes level 1, depth 3 level 2; the page title (depth 1) is skipped.
 */
export function outlineItems(headings: ReadonlyArray<{ depth: number; slug: string; text: string }>): OutlineItem[] {
  const items: OutlineItem[] = [];
  for (const heading of headings) {
    if (heading.depth !== 2 && heading.depth !== 3) continue;
    let id = heading.slug;
    let label = heading.text;
    const open = label.lastIndexOf(' {#');
    if (open !== -1 && label.endsWith('}')) {
      id = label.slice(open + 3, -1);
      label = label.slice(0, open);
    }
    items.push({ id, label, level: heading.depth === 2 ? 1 : 2 });
  }
  return items;
}
