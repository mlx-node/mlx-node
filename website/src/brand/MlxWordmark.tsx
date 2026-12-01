import { useId } from 'react';

/** The mlx-node wordmark, traced from images/logo.png (spec E4). Units are the PNG's pixels, origin at (98, 404). */
export const WORDMARK = {
  width: 828,
  height: 226,
  m: '1,1 54,1 125,124 196,1 249,1 249,215 194,215 194,99 139,193 109,193 55,99 55,215 1,215',
  l: '288,1 347,1 347,166 448,166 448,215 288,215',
  x: '460,1 527,1 568.5,63 611,1 677,1 606,107 682,215 612,215 567,149 524,215 455,215 531,107',
  hex: '763.5,77.5 827,114.5 827,188 763.5,225 700,188 700,114.5',
  hexFill: '#639860',
} as const;

/** The X gradient: the only gradient on the site. */
export function XGradient({ id }: { id: string }) {
  return (
    <linearGradient id={id} gradientUnits="userSpaceOnUse" x1="455" y1="0" x2="682" y2="0">
      <stop offset="0" stopColor="#bdbdbb" />
      <stop offset="0.3" stopColor="#bdbdbb" />
      <stop offset="0.62" stopColor="#c3967f" />
      <stop offset="1" stopColor="#c9714a" />
    </linearGradient>
  );
}

interface MlxWordmarkProps {
  /** Height in px; the width follows the wordmark's proportions. */
  height?: number;
  className?: string;
}

/** M and L take the text color, so the wordmark follows the theme. */
export function MlxWordmark({ height = 24, className }: MlxWordmarkProps) {
  const gradient = `mlx-x-${useId()}`;
  const width = (height * WORDMARK.width) / WORDMARK.height;
  return (
    <svg
      role="img"
      aria-label="mlx-node"
      viewBox={`0 0 ${WORDMARK.width} ${WORDMARK.height}`}
      width={width}
      height={height}
      className={className}
    >
      <defs>
        <XGradient id={gradient} />
      </defs>
      <polygon fill="currentColor" points={WORDMARK.m} />
      <polygon fill="currentColor" points={WORDMARK.l} />
      <polygon fill={`url(#${gradient})`} points={WORDMARK.x} />
      <polygon fill={WORDMARK.hexFill} points={WORDMARK.hex} />
    </svg>
  );
}
