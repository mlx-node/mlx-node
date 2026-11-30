import styles from './SourceLines.module.css';

export interface SourceLine {
  /** The figure, then the setup: machine, model, date, runs. */
  text: string;
  link: { label: string; href: string };
}

/**
 * The sources of the measured numbers, one line each, with the figure repeated as text. The stats band needs a script
 * to show its numbers, so without one these lines carry them.
 */
export function SourceLines({ items }: { items: SourceLine[] }) {
  return (
    <ol className={styles.list}>
      {items.map((item) => (
        <li key={item.text} className={styles.item}>
          {item.text} <a href={item.link.href}>{item.link.label}</a>
        </li>
      ))}
    </ol>
  );
}
