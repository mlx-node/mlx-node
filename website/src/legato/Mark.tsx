import styles from './Mark.module.css';

/** The slur and the notes of the Legato mark, on the app's 24 unit grid (apps/legato/Shared/LegatoMark.swift). */
const SLUR = 'M2.6 12.6Q12 25.4 21.4 12.6Q12 20.2 2.6 12.6Z';

/** The sign of Legato: two notes and the slur under them, as in a score. */
export function LegatoMark({ size = 24, className }: { size?: number; className?: string }) {
  return (
    <svg className={className} width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <circle cx="7" cy="7.1" r="2.5" />
      <circle cx="17" cy="7.1" r="2.5" />
      <path d={SLUR} stroke="currentColor" strokeWidth="1.1" strokeLinejoin="round" />
    </svg>
  );
}

/** The app icon: the mark on its black tile. */
export function LegatoIcon({ size = 48, className = '' }: { size?: number; className?: string }) {
  return (
    <span className={`${styles.icon} ${className}`} style={{ width: size, height: size }}>
      <LegatoMark size={Math.round(size * 0.62)} />
    </span>
  );
}
