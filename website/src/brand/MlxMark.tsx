import { useId } from 'react';

import { XGradient } from './MlxWordmark';
import { WORDMARK } from './wordmark';

/** The X and the hexagon of the wordmark. A lone hexagon reads as the Node.js mark, so it is never used alone. */
const VIEW = { x: 452, width: 378 } as const;

interface MlxMarkProps {
  /** Height in px; the width follows the mark's proportions. */
  height?: number;
  /** Accessible name. Leave it out when text beside the mark already names it. */
  label?: string;
  className?: string;
}

export function MlxMark({ height = 20, label, className }: MlxMarkProps) {
  const gradient = `mlx-mark-${useId()}`;
  const width = (height * VIEW.width) / WORDMARK.height;
  const name = label ? { role: 'img', 'aria-label': label } : { 'aria-hidden': true };
  return (
    <svg
      {...name}
      viewBox={`${VIEW.x} 0 ${VIEW.width} ${WORDMARK.height}`}
      width={width}
      height={height}
      className={className}
    >
      <defs>
        <XGradient id={gradient} />
      </defs>
      <polygon fill={`url(#${gradient})`} points={WORDMARK.x} />
      <polygon fill={WORDMARK.hexFill} points={WORDMARK.hex} />
    </svg>
  );
}
