import { type ReactElement, type RefObject, useEffect, useRef, useState } from 'react';

import styles from './source-link.module.css';

export interface SourceLinkProps {
  /** The box both ends live in. The overlay covers it, so it must be positioned. */
  root: RefObject<HTMLElement | null>;
  /**
   * The linked pair, or null for no line. The far end is `[data-link-from~=key]` (its left edge), the near end
   * `[data-link-to~=key]` (the right edge of its last line box). Each end must sit inside a `[data-link-clip]` scroll
   * box; a line whose end is scrolled out of its box is not drawn.
   */
  link: { key: string; color: string } | null;
}

interface Geometry {
  d: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function endBox(root: HTMLElement, attr: string, key: string): DOMRect | null {
  const node = root.querySelector(`[${attr}~="${CSS.escape(key)}"]`);
  if (node === null) return null;
  const boxes = node.getClientRects();
  if (boxes.length === 0) return null;
  const box = attr === 'data-link-to' ? boxes[boxes.length - 1]! : node.getBoundingClientRect();
  const clip = node.closest('[data-link-clip]');
  if (clip !== null) {
    const area = clip.getBoundingClientRect();
    const mid = box.top + box.height / 2;
    if (mid < area.top || mid > area.bottom || box.right < area.left || box.left > area.right) return null;
  }
  return box;
}

function measure(root: HTMLElement, key: string): Geometry | null {
  const from = endBox(root, 'data-link-from', key);
  const to = endBox(root, 'data-link-to', key);
  if (from === null || to === null) return null;
  const origin = root.getBoundingClientRect();
  // The rects are screen px, the overlay draws in the root's own px: a root in a scaled box (CSS zoom or a transform,
  // as on a What's new stage) would scale the line a second time.
  const sx = Math.abs(origin.width - root.offsetWidth) < 1 ? 1 : origin.width / root.offsetWidth;
  const sy = Math.abs(origin.height - root.offsetHeight) < 1 ? 1 : origin.height / root.offsetHeight;
  const x1 = Math.round((from.left - origin.left) / sx);
  const y1 = Math.round((from.top + Math.min(from.height / 2, 18 * sy) - origin.top) / sy);
  const x2 = Math.round((to.right - origin.left) / sx + 2);
  const y2 = Math.round((to.top + to.height / 2 - origin.top) / sy);
  const bend = Math.max(24, Math.abs(x1 - x2) / 2);
  return { d: `M ${x1} ${y1} C ${x1 - bend} ${y1}, ${x2 + bend} ${y2}, ${x2} ${y2}`, x1, y1, x2, y2 };
}

/**
 * One curved line from a row to its source span, drawn over `root` while `link` is set. The line draws in, follows
 * scrolling and resizing on requestAnimationFrame (writing the path only when it changed), and fades out. Decorative:
 * the linked row and the tinted span carry the same information.
 */
export function SourceLink({ root, link }: SourceLinkProps): ReactElement {
  const groupRef = useRef<SVGGElement | null>(null);
  const pathRef = useRef<SVGPathElement | null>(null);
  const fromRef = useRef<SVGCircleElement | null>(null);
  const toRef = useRef<SVGCircleElement | null>(null);
  const key = link?.key ?? null;
  // The last color stays while the line fades out.
  const [color, setColor] = useState(link?.color);
  if (link !== null && link.color !== color) setColor(link.color);

  useEffect(() => {
    const group = groupRef.current;
    const host = root.current;
    if (group === null || host === null || key === null) {
      group?.removeAttribute('data-on');
      return;
    }
    let frame = 0;
    let last = '';
    let shown = false;
    const tick = (): void => {
      frame = requestAnimationFrame(tick);
      const svg = group.ownerSVGElement;
      const geometry = svg !== null && svg.getClientRects().length > 0 ? measure(host, key) : null;
      if (geometry === null) {
        if (shown) group.removeAttribute('data-on');
        shown = false;
        return;
      }
      if (geometry.d !== last) {
        last = geometry.d;
        pathRef.current?.setAttribute('d', geometry.d);
        fromRef.current?.setAttribute('cx', String(geometry.x1));
        fromRef.current?.setAttribute('cy', String(geometry.y1));
        toRef.current?.setAttribute('cx', String(geometry.x2));
        toRef.current?.setAttribute('cy', String(geometry.y2));
      }
      if (!shown) {
        shown = true;
        // A new line draws in from its row each time it appears.
        group.removeAttribute('data-on');
        void group.getBoundingClientRect();
        group.setAttribute('data-on', '');
      }
    };
    frame = requestAnimationFrame(tick);
    // The loop stops while the root is off screen (the website keeps a demo's last frame mounted after it scrolls
    // away) and starts again when it comes back.
    const seen =
      typeof IntersectionObserver === 'undefined'
        ? null
        : new IntersectionObserver((entries) => {
            const visible = entries[entries.length - 1]?.isIntersecting ?? true;
            if (visible && frame === 0) {
              frame = requestAnimationFrame(tick);
            } else if (!visible && frame !== 0) {
              cancelAnimationFrame(frame);
              frame = 0;
            }
          });
    seen?.observe(host);
    return () => {
      seen?.disconnect();
      cancelAnimationFrame(frame);
      group.removeAttribute('data-on');
    };
  }, [root, key]);

  return (
    <svg className={styles.root} aria-hidden="true" focusable="false">
      <g ref={groupRef} className={styles.group} style={{ color }}>
        <path ref={pathRef} className={styles.line} pathLength={1} />
        <circle ref={fromRef} className={styles.anchor} r={3} />
        <circle ref={toRef} className={styles.anchorFar} r={3} />
      </g>
    </svg>
  );
}
