import type { ReactNode } from 'react';

export interface IconProps {
  size?: number;
  className?: string;
  'data-tone'?: string;
}

export type Icon = (props: IconProps) => ReactNode;

/** `lines` is every line of the icon in one path. Each solid part is its own path, so it can grow around its middle. */
function icon(lines: string, ...solids: string[]): Icon {
  return ({ size = 16, ...rest }) => (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...rest}
    >
      {solids.map((solid) => (
        <path key={solid} d={solid} fill="currentColor" strokeWidth="0.9" data-solid="" />
      ))}
      {lines === '' ? null : <path d={lines} strokeWidth="1.75" pathLength="1" />}
    </svg>
  );
}

function dot(x: number, y: number, r: number): string {
  return `M${x} ${y}m${-r} 0a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
}

/** The slur of Legato's mark, under what the app writes itself. */
const SLUR = 'M4.5 18.9Q12 24 19.5 18.9Q12 21.1 4.5 18.9Z';
const RIGHT_HALF =
  'M15.9 4.6H18.1A2.4 2.4 0 0 1 20.5 7V17A2.4 2.4 0 0 1 18.1 19.4H15.9A2.4 2.4 0 0 1 13.5 17V7A2.4 2.4 0 0 1 15.9 4.6Z';

// The paths of the app (apps/legato/Shared/IconTable.swift). Change both together.

export const Improve = icon('', 'M12 2.4Q13 7.9 18.6 9Q13 10.1 12 15.6Q11 10.1 5.4 9Q11 7.9 12 2.4Z', SLUR);
export const Check = icon('M5.6 9.6 10 14 18.6 4.8', SLUR);
export const Translate = icon(
  'M2.8 7.4H13.8M11.2 7.4C10.2 11.4 7.4 14.2 3.6 15.6M5.6 7.4C6.4 10.4 8.4 12.6 10.8 13.8M12.4 20.8 16.7 11.2 21 20.8M13.9 17.6H19.5',
  dot(8.3, 3.9, 1.55),
);
export const Explain = icon(
  'M9 17.6V16.4C9 14.6 6 13.4 6 9.6A6 6 0 0 1 18 9.6C18 13.4 15 14.6 15 16.4V17.6Z',
  dot(12, 9.6, 1.9),
  'M8.8 20.4Q12 23.2 15.2 20.4Q12 21.4 8.8 20.4Z',
);
export const Shorten = icon('M2.8 12H8M5.4 9 8.2 12 5.4 15M21.2 12H16M18.6 9 15.8 12 18.6 15', dot(12, 12, 2.1));
export const Sounds = icon('M11.4 17.2V3.6C12 7 17.4 7.2 17.4 12.4', dot(8.2, 17.2, 3.4));
export const Define = icon('M5 18.7V5.8A2.8 2.8 0 0 1 7.8 3H19V21H7.3A2.3 2.3 0 0 1 7.3 16.4H19', dot(12, 9.7, 2.2));
export const Friendly = icon(
  dot(12, 12, 9),
  dot(8.7, 9.8, 1.35),
  dot(15.3, 9.8, 1.35),
  'M7 13.6Q12 19.8 17 13.6Q12 16.6 7 13.6Z',
);
export const Professional = icon(
  'M6.4 7.6H17.6A2.9 2.9 0 0 1 20.5 10.5V16.6A2.9 2.9 0 0 1 17.6 19.5H6.4A2.9 2.9 0 0 1 3.5 16.6V10.5A2.9 2.9 0 0 1 6.4 7.6ZM8.6 7.6V6.2A2 2 0 0 1 10.6 4.2H13.4A2 2 0 0 1 15.4 6.2V7.6M3.5 12.6H9.8M14.2 12.6H20.5',
  dot(12, 13, 2),
);
export const Confident = icon(
  '',
  'M13.4 2.9 5.2 13.1A.7.7 0 0 0 5.8 14.3H10.9L9.6 20.6A.6.6 0 0 0 10.7 21.1L18.8 10.9A.7.7 0 0 0 18.2 9.7H13.1L14.5 3.4A.6.6 0 0 0 13.4 2.9Z',
);
export const Simplify = icon('M4 6.2H20M4 12H13', dot(6, 17.9, 2.2));
export const Notes = icon(
  'M7 11.8 15 3.8A2.1 2.1 0 0 1 18 3.8L18.5 4.3A2.1 2.1 0 0 1 18.5 7.3L10.5 15.3 6 16.3Z',
  SLUR,
);

export const History = icon('M3.6 12A8.4 8.4 0 1 0 6.2 5.9L3.6 8.4M3.6 3.9V8.4H8.1M12 12V7.4', dot(12, 12, 1.7));
export const Pin = icon('M8.6 3.4H15.4M9.7 3.4V9.2L6.4 13.4V15H17.6V13.4L14.3 9.2V3.4M12 15V20.8');
export const Close = icon('M6 6 18 18M18 6 6 18');
export const Chevron = icon('M6 9 12 15 18 9');
export const Swap = icon('M7.4 4.6 4 8 7.4 11.4M4 8H19M16.6 12.6 20 16 16.6 19.4M20 16H5');
export const More = icon('', dot(5.6, 12, 1.55), dot(12, 12, 1.55), dot(18.4, 12, 1.55));

export const Speak = icon(
  'M15.6 9.2A4 4 0 0 1 15.6 14.8M18.4 6.4A7.9 7.9 0 0 1 18.4 17.6',
  'M3.6 10.1V13.9A.9.9 0 0 0 4.5 14.8H7L10.7 18.1A.7.7 0 0 0 11.9 17.6V6.4A.7.7 0 0 0 10.7 5.9L7 9.2H4.5A.9.9 0 0 0 3.6 10.1Z',
);
export const Copy = icon(
  'M11.4 8.6H17.6A2.8 2.8 0 0 1 20.4 11.4V17.6A2.8 2.8 0 0 1 17.6 20.4H11.4A2.8 2.8 0 0 1 8.6 17.6V11.4A2.8 2.8 0 0 1 11.4 8.6ZM15.2 5.2A2.8 2.8 0 0 0 12.6 3.6H6.4A2.8 2.8 0 0 0 3.6 6.4V12.6A2.8 2.8 0 0 0 5.2 15.2',
);
export const Done = icon('M5 12.6 9.6 17.2 19 7.4');
export const Again = icon('M20.4 12A8.4 8.4 0 1 1 17.8 5.9L20.4 8.4M20.4 3.9V8.4H15.9');
export const Changes = icon('M12 4V13M7.5 8.5H16.5M7.5 18.8H16.5');
export const Stop = icon(
  dot(12, 12, 9),
  'M10.2 8.4H13.8A1.8 1.8 0 0 1 15.6 10.2V13.8A1.8 1.8 0 0 1 13.8 15.6H10.2A1.8 1.8 0 0 1 8.4 13.8V10.2A1.8 1.8 0 0 1 10.2 8.4Z',
);
export const Compare = icon(
  `M5.9 4.6H8.1A2.4 2.4 0 0 1 10.5 7V17A2.4 2.4 0 0 1 8.1 19.4H5.9A2.4 2.4 0 0 1 3.5 17V7A2.4 2.4 0 0 1 5.9 4.6Z${RIGHT_HALF}`,
  RIGHT_HALF,
);
export const Computer = icon(
  'M5.8 4.2H18.2A2.8 2.8 0 0 1 21 7V13.6A2.8 2.8 0 0 1 18.2 16.4H5.8A2.8 2.8 0 0 1 3 13.6V7A2.8 2.8 0 0 1 5.8 4.2ZM8.4 20.2H15.6',
);
export const Cloud = icon('M7.2 18.8A4.5 4.5 0 0 1 6.7 9.9 6 6 0 0 1 18.2 11 3.9 3.9 0 0 1 17.3 18.8Z');
