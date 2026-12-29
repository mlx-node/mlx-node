import { type CSSProperties, type ReactElement, useId } from 'react';

import { svgId } from '../chart/paths';
import styles from './muse-card.module.css';

/** Meta's mark (Simple Icons `meta.svg`, CC0) on a 25 x 17 grid: `@` a full dot, `o` a middle one, `.` a small one. */
const MARK = [
  '     oo@o.      o@oo     ',
  '   .@@@@@@o   .@@@@@@.   ',
  '  .@@@@@@@@@ .@@o.o@@@.  ',
  '  @@@o  .@@@o@@o    @@@  ',
  ' o@@o     @@@@o      @@o ',
  ' @@@      .@@@.      o@@ ',
  '.@@o       @@@@       @@.',
  'o@@.      o@@@@.      @@o',
  '@@@      .@@o@@@      o@@',
  '@@@      @@o o@@o     o@@',
  '@@o     o@@   @@@.    .@@',
  '@@o    .@@o   o@@@    .@@',
  '@@@    @@@     @@@o   o@@',
  'o@@.  @@@.     .@@@o  @@o',
  '.@@@@@@@o       o@@@@@@@.',
  ' o@@@@@o         o@@@@@o ',
  '  .o@o.           .o@o.  ',
] as const;

/** The dots sit on the lattice of the stylesheet: one every 7 px, the mark from column 3 and row 7. */
const PITCH = 7;
const FIRST_COLUMN = 3;
const FIRST_ROW = 7;
const COLUMNS = MARK[0].length;
const WIDTH = 224;
const HEIGHT = 217;
const LEFT = FIRST_COLUMN * PITCH;

/** Every dot of one size as one path: a line of no length with round ends is a dot as wide as the stroke. */
function dotPath(size: string): string {
  let d = '';
  MARK.forEach((row, y) => {
    for (let x = 0; x < row.length; x += 1) {
      if (row[x] === size) d += `M${(x + FIRST_COLUMN + 0.5) * PITCH} ${(y + FIRST_ROW + 0.5) * PITCH}h0`;
    }
  });
  return d;
}

const SMALL = dotPath('.');
const MIDDLE = dotPath('o');
const FULL = dotPath('@');

function Dots({
  className,
  stroke,
  widths,
}: {
  className: string;
  stroke?: string;
  widths: readonly [number, number, number];
}): ReactElement {
  return (
    <svg className={className} width={WIDTH} height={HEIGHT} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} stroke={stroke}>
      <path strokeWidth={widths[0]} d={SMALL} />
      <path strokeWidth={widths[1]} d={MIDDLE} />
      <path strokeWidth={widths[2]} d={FULL} />
    </svg>
  );
}

/** Meta's mark in lit dots over a dot lattice; `fill` (0-1) lights its columns from the left. */
export function MetaDots({ fill }: { fill: number }): ReactElement {
  const id = svgId(useId());
  const dark = WIDTH - (LEFT + Math.round(Math.min(1, Math.max(0, fill)) * COLUMNS) * PITCH);
  return (
    <div className={styles.art} style={{ '--dark': `${dark}px` } as CSSProperties} aria-hidden="true">
      <span className={styles.lattice} />
      <svg width="0" height="0" className={styles.defs}>
        <linearGradient id={id} gradientUnits="userSpaceOnUse" x1={LEFT} x2={LEFT + COLUMNS * PITCH} y1="0" y2="0">
          <stop offset="0" className={styles.edge} />
          <stop offset="0.5" className={styles.middle} />
          <stop offset="1" className={styles.edge} />
        </linearGradient>
      </svg>
      <Dots className={styles.off} widths={[2.4, 2.4, 2.4]} />
      <Dots className={styles.lit} stroke={`url(#${id})`} widths={[2.6, 4.2, 5.6]} />
      <Dots className={styles.glimmer} widths={[3, 4.8, 6.4]} />
    </div>
  );
}
