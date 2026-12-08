import { useId } from 'react';

import { WORDMARK, X_GRADIENT } from './wordmark';

/** The X gradient as an SVG element, for a <defs> block. */
export function XGradient({ id }: { id: string }) {
  return (
    <linearGradient id={id} gradientUnits="userSpaceOnUse" x1={X_GRADIENT.x1} y1="0" x2={X_GRADIENT.x2} y2="0">
      {X_GRADIENT.stops.map(([offset, color]) => (
        <stop key={offset} offset={offset} stopColor={color} />
      ))}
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
