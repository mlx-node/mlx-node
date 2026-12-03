import { HeroMesh } from '@/components/arc/blocks/hero-section/hero-mesh';
import type { HeroMeshPoint } from '@/components/arc/blocks/hero-section/hero-mesh';

import styles from './HeroBackdrop.module.css';

/**
 * Brand tints a few steps off the page, in the order they paint: sage (the mark's hexagon) at the top left, slate (the
 * mascot's navy) at the top right, amber low right, and copper (the mark's X) low and wide, so it lights the gutters
 * beside the Chat window. Colors live in the stylesheet, one palette per theme.
 */
const MESH: HeroMeshPoint[] = [
  { x: 0.03, y: 0.34, spread: 0.52 },
  { x: 0.97, y: 0.2, spread: 0.52 },
  { x: 0.86, y: 0.8, spread: 0.44 },
  { x: 0.42, y: 0.86, spread: 0.62 },
];

/**
 * The landing hero's background: Arc's HeroMesh (the background render of Gradient mesh). The server HTML holds its
 * CSS frame, which is what shows without JavaScript; the island adds the grain and a slow drift, still under reduced
 * motion, paused off screen and in a hidden tab.
 */
export default function HeroBackdrop() {
  return <HeroMesh className={styles.mesh} points={MESH} grain={0.12} speed={0.4} />;
}
