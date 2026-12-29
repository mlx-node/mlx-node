import type { HeroMeshPoint } from '@/components/arc/blocks/hero-section/hero-mesh';
import { HeroMesh } from '@/components/arc/blocks/hero-section/hero-mesh';

import styles from './Backdrop.module.css';

const MESH: HeroMeshPoint[] = [
  { x: 0.04, y: 0.3, spread: 0.52 },
  { x: 0.96, y: 0.22, spread: 0.52 },
  { x: 0.84, y: 0.84, spread: 0.46 },
  { x: 0.34, y: 0.88, spread: 0.6 },
];

/** The backdrop of the home hero in the colors of Legato's actions: blue, violet and green. */
export default function Backdrop() {
  return <HeroMesh className={styles.mesh} points={MESH} grain={0.12} speed={0.4} />;
}
