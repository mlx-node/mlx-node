import { marks, type MarkId } from '@/components/lobe-icons/marks';

/**
 * A model maker's mark in the text color. Decoration only: the maker's name is always beside it or on the control that
 * holds it, so it has no title (a title would add a browser tooltip) and is hidden from assistive technology.
 */
export function MakerMark({ id, className }: { id: MarkId; className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="currentColor"
      fillRule="evenodd"
      aria-hidden="true"
      focusable="false"
      className={className}
    >
      {marks[id].map((d) => (
        <path key={d} d={d} />
      ))}
    </svg>
  );
}
