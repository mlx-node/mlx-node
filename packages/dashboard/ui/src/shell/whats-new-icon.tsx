import type { ReactElement } from 'react';

/** The app icon for a demo's notice, drawn small. The website allows only pictures that a demo draws in its source. */
export function AppIcon({ className }: { className?: string }): ReactElement {
  return (
    <svg className={className} viewBox="0 0 512 512" aria-hidden="true">
      <rect x="4" y="4" width="504" height="504" rx="112" fill="#f0f1ea" stroke="#c4c6bf" strokeWidth="8" />
      <circle cx="256" cy="256" r="212" fill="#141a30" />
      <path d="M92 392C92 316 150 280 246 280s150 48 150 112c-38 48-84 76-140 76S130 440 92 392Z" fill="#2c2c34" />
      <path d="M116 300c64 4 70 46 132 46 44 0 66-22 88-50v36c-18 30-46 48-88 48-66 0-72-60-132-56Z" fill="#fff" />
      <g fill="#2c2c34" stroke="#f0f1ea" strokeWidth="14" strokeLinejoin="round">
        <ellipse cx="134" cy="146" rx="54" ry="86" transform="rotate(-16 134 146)" />
        <ellipse cx="376" cy="146" rx="54" ry="86" transform="rotate(16 376 146)" />
        <path d="M255 88c84 0 130 50 134 118 2 54-56 98-134 98s-136-44-134-98c4-68 50-118 134-118Z" />
      </g>
      <ellipse cx="136" cy="148" rx="30" ry="60" transform="rotate(-16 136 148)" fill="#f2604f" />
      <ellipse cx="374" cy="148" rx="30" ry="60" transform="rotate(16 374 148)" fill="#f2604f" />
      <ellipse cx="255" cy="200" rx="112" ry="90" fill="#2c2c34" />
      <ellipse cx="270" cy="230" rx="50" ry="54" fill="#e9e5dc" />
      <ellipse cx="275" cy="216" rx="25" ry="18" fill="#12141f" />
      <path d="M248 254q27-24 54 0" fill="none" stroke="#12141f" strokeWidth="9" strokeLinecap="round" />
      <path d="m200 160 40 10M304 168l22-8" stroke="#eadfc4" strokeWidth="16" strokeLinecap="round" />
      <circle cx="208" cy="194" r="17" fill="#fff" />
      <circle cx="210" cy="197" r="11" fill="#12141f" />
      <circle cx="318" cy="192" r="17" fill="#fff" />
      <circle cx="316" cy="195" r="11" fill="#12141f" />
      <path
        d="M318 308h152l-34 124H176v-20h100Z"
        fill="#1b2138"
        stroke="#0d1122"
        strokeWidth="12"
        strokeLinejoin="round"
      />
      <path
        d="M372 344c-14 0-4 20-16 22 12 2 2 22 16 22M390 344c14 0 4 20 16 22-12 2-2 22-16 22"
        fill="none"
        stroke="#f5a83c"
        strokeWidth="8"
        strokeLinecap="round"
      />
    </svg>
  );
}
