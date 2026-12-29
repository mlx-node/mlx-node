/** The brace of a score: it holds the parts that play together. `upright` stands before them, `flat` lies over them. */
export function Brace({ flat = false, className }: { flat?: boolean; className?: string }) {
  return (
    <svg
      className={className}
      viewBox={flat ? '0 0 100 20' : '0 0 20 100'}
      preserveAspectRatio="none"
      fill="currentColor"
      aria-hidden="true"
    >
      <path
        d={
          flat
            ? 'M0 19.8C8 2 40 16 50 0.4C60 16 92 2 100 19.8C91 10 62 21.5 50 6.5C38 21.5 9 10 0 19.8Z'
            : 'M19.8 0C2 8 16 40 0.4 50C16 60 2 92 19.8 100C10 91 21.5 62 6.5 50C21.5 38 10 9 19.8 0Z'
        }
      />
    </svg>
  );
}
