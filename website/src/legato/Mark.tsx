import styles from './Mark.module.css';

/** The slur and the notes of the Legato mark, on the app's 24 unit grid (apps/legato/Shared/LegatoMark.swift). */
const SLUR = 'M2.6 12.6Q12 25.4 21.4 12.6Q12 20.2 2.6 12.6Z';

export interface LegatoMarkProps {
  size?: number;
  /** The slur draws itself again and again, as in the app while the model works. */
  working?: boolean;
  className?: string;
}

/** The sign of Legato: two notes and the slur under them, as in a score. */
export function LegatoMark({ size = 24, working = false, className }: LegatoMarkProps) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
      data-working={working ? '' : undefined}
    >
      <circle cx="7" cy="7.1" r="2.5" />
      <circle cx="17" cy="7.1" r="2.5" />
      <path className={styles.ghost} d={SLUR} />
      <path className={styles.slur} d={SLUR} stroke="currentColor" strokeWidth="1.1" strokeLinejoin="round" />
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
