const MARGIN = 8;

/** Scrolls the panel up or down until the node shows. Never sideways: a month that slides in stands beside its place. */
export function reveal(panel: HTMLElement, node: HTMLElement): void {
  const box = panel.getBoundingClientRect();
  const at = node.getBoundingClientRect();
  // The panel grows a little as it opens.
  const scale = box.height / panel.offsetHeight || 1;
  const over = (box.top - at.top) / scale + MARGIN;
  const under = (at.bottom - box.bottom) / scale + MARGIN;
  if (over > 0) panel.scrollTop -= over;
  else if (under > 0) panel.scrollTop += under;
}
